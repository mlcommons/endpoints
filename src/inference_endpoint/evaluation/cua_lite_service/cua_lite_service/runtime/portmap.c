/*
 * liblite_portmap.so: per-desktop ports for OSWorld desktops that share the node's network (pyxis containers, no
 * network namespace). Preloaded into every desktop process through /etc/ld.so.preload. The desktop's slot N is read
 * once from /armgp_ctl/slot (a per-desktop mount); without that file every call passes through unchanged.
 *
 *   TCP ports the image, CUA-Lite and the OSWorld graders hardcode inside the desktop move to BASE + N:
 *     5000 (osworld Flask server)  -> 21000+N     1337 (Chrome DevTools) -> 22000+N    9222 (Chrome) -> 23000+N
 *     8080 (VLC HTTP)              -> 24000+N     5901 (VNC of :1)       -> 25000+N    6901 (noVNC)  -> 26000+N
 *     5432                         -> 27000+N     48080                  -> 28000+N
 *   bind() is remapped for any address; connect() only for loopback/unspecified destinations (the desktop talking to
 *   itself). getsockname()/getpeername() map back, so every program still sees the standard port.
 *   Abstract unix sockets are network-namespace scoped, so shared between desktops on the node, and the desktop's
 *   own use fixed names: X display :1 "@/tmp/.X11-unix/X1", and GNOME's session manager "@/tmp/.ICE-unix/<pid>"
 *   (every desktop has its own PID namespace, so the same pids). Every abstract name becomes "@lite<N>" + name for
 *   bind/connect/sendto, mapped back for getsockname/getpeername.
 * Built inside the desktop image with its own gcc:  gcc -O2 -shared -fPIC -o liblite_portmap.so portmap.c -ldl
 */
#include <arpa/inet.h>
#include <dlfcn.h>
#include <errno.h>
#include <netinet/in.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>

#ifndef RTLD_NEXT
#define RTLD_NEXT ((void *)-1l)
#endif

#define NSLOT 1000
static const unsigned short FROM[] = {5000, 1337, 9222, 8080, 5901, 6901, 5432, 48080};
static const unsigned short BASE[] = {21000, 22000, 23000, 24000, 25000, 26000, 27000, 28000};
#define NMAP (sizeof FROM / sizeof FROM[0])

static int slot_cache = -2;

static int slot(void) {
    if (slot_cache == -2) {
        int saved = errno, s = -1;
        FILE *f = fopen("/armgp_ctl/slot", "r");
        if (f) {
            if (fscanf(f, "%d", &s) != 1) s = -1;
            fclose(f);
        }
        slot_cache = (s >= 0 && s < NSLOT) ? s : -1;
        errno = saved;
    }
    return slot_cache;
}

static int fwd(unsigned short p) {
    for (unsigned i = 0; i < NMAP; i++)
        if (p == FROM[i]) return BASE[i] + slot();
    return -1;
}

static int rev(unsigned short p) {
    for (unsigned i = 0; i < NMAP; i++)
        if (p == BASE[i] + slot()) return FROM[i];
    return -1;
}

static int is_local(const struct sockaddr *sa) {
    if (sa->sa_family == AF_INET) {
        uint32_t a = ntohl(((const struct sockaddr_in *)sa)->sin_addr.s_addr);
        return (a >> 24) == 127 || a == 0;
    }
    if (sa->sa_family == AF_INET6) {
        const struct in6_addr *a = &((const struct sockaddr_in6 *)sa)->sin6_addr;
        return IN6_IS_ADDR_LOOPBACK(a) || IN6_IS_ADDR_UNSPECIFIED(a) ||
               (IN6_IS_ADDR_V4MAPPED(a) && a->s6_addr[12] == 127);
    }
    return 0;
}

/* Copy addr into out with the port or the X abstract name remapped; returns the new length, or 0 to leave it alone. */
static socklen_t remap(const struct sockaddr *addr, socklen_t len, struct sockaddr_storage *out, int any_addr) {
    if (!addr || slot() < 0 || len > sizeof *out) return 0;
    if (addr->sa_family == AF_INET || addr->sa_family == AF_INET6) {
        if (!any_addr && !is_local(addr)) return 0;
        unsigned short p = ntohs(addr->sa_family == AF_INET ? ((const struct sockaddr_in *)addr)->sin_port
                                                            : ((const struct sockaddr_in6 *)addr)->sin6_port);
        int np = fwd(p);
        if (np < 0) return 0;
        memcpy(out, addr, len);
        if (addr->sa_family == AF_INET) ((struct sockaddr_in *)out)->sin_port = htons((unsigned short)np);
        else ((struct sockaddr_in6 *)out)->sin6_port = htons((unsigned short)np);
        return len;
    }
    if (addr->sa_family == AF_UNIX) {
        const struct sockaddr_un *u = (const struct sockaddr_un *)addr;
        size_t off = offsetof(struct sockaddr_un, sun_path);
        if (len <= off + 1 || u->sun_path[0] != '\0') return 0;
        size_t n = len - off - 1;                      /* name bytes after the leading NUL */
        char pre[16];
        int pn = snprintf(pre, sizeof pre, "lite%d", slot());
        if (pn <= 0 || n + (size_t)pn > sizeof u->sun_path - 1) return 0;
        if (n >= (size_t)pn && memcmp(u->sun_path + 1, pre, (size_t)pn) == 0) return 0;   /* already ours */
        struct sockaddr_un *o = (struct sockaddr_un *)out;
        memset(o, 0, sizeof *o);
        o->sun_family = AF_UNIX;
        memcpy(o->sun_path + 1, pre, (size_t)pn);
        memcpy(o->sun_path + 1 + pn, u->sun_path + 1, n);
        return (socklen_t)(off + 1 + pn + n);
    }
    return 0;
}

/* Map addr back to the standard port / abstract name in place. cap is the caller's buffer size (*len before the call):
 * when the kernel truncated the address, *len is the full length, so only the first min(cap, *len) bytes are there. */
static void unmap(struct sockaddr *addr, socklen_t cap, socklen_t *len) {
    if (!addr || !len || slot() < 0) return;
    size_t have = *len < cap ? *len : cap;
    if (have < sizeof addr->sa_family) return;
    if (addr->sa_family == AF_UNIX) {
        struct sockaddr_un *u = (struct sockaddr_un *)addr;
        size_t off = offsetof(struct sockaddr_un, sun_path);
        char pre[16];
        int pn = snprintf(pre, sizeof pre, "lite%d", slot());
        if (have > off + 1 + (size_t)pn && u->sun_path[0] == '\0' && memcmp(u->sun_path + 1, pre, (size_t)pn) == 0) {
            memmove(u->sun_path + 1, u->sun_path + 1 + pn, have - off - 1 - (size_t)pn);
            *len -= (socklen_t)pn;     /* the full unmapped length, as the kernel reports a truncated one */
        }
        return;
    }
    if (addr->sa_family == AF_INET && have >= offsetof(struct sockaddr_in, sin_port) + sizeof(in_port_t)) {
        int p = rev(ntohs(((struct sockaddr_in *)addr)->sin_port));
        if (p >= 0) ((struct sockaddr_in *)addr)->sin_port = htons((unsigned short)p);
    } else if (addr->sa_family == AF_INET6 && have >= offsetof(struct sockaddr_in6, sin6_port) + sizeof(in_port_t)) {
        int p = rev(ntohs(((struct sockaddr_in6 *)addr)->sin6_port));
        if (p >= 0) ((struct sockaddr_in6 *)addr)->sin6_port = htons((unsigned short)p);
    }
}

int bind(int fd, const struct sockaddr *addr, socklen_t len) {
    static int (*real)(int, const struct sockaddr *, socklen_t);
    if (!real) real = (int (*)(int, const struct sockaddr *, socklen_t))dlsym(RTLD_NEXT, "bind");
    struct sockaddr_storage s;
    socklen_t n = remap(addr, len, &s, 1);
    return n ? real(fd, (struct sockaddr *)&s, n) : real(fd, addr, len);
}

int connect(int fd, const struct sockaddr *addr, socklen_t len) {
    static int (*real)(int, const struct sockaddr *, socklen_t);
    if (!real) real = (int (*)(int, const struct sockaddr *, socklen_t))dlsym(RTLD_NEXT, "connect");
    struct sockaddr_storage s;
    socklen_t n = remap(addr, len, &s, 0);
    return n ? real(fd, (struct sockaddr *)&s, n) : real(fd, addr, len);
}

int getsockname(int fd, struct sockaddr *addr, socklen_t *len) {
    static int (*real)(int, struct sockaddr *, socklen_t *);
    if (!real) real = (int (*)(int, struct sockaddr *, socklen_t *))dlsym(RTLD_NEXT, "getsockname");
    socklen_t cap = len ? *len : 0;
    int rc = real(fd, addr, len);
    if (rc == 0) unmap(addr, cap, len);
    return rc;
}

int getpeername(int fd, struct sockaddr *addr, socklen_t *len) {
    static int (*real)(int, struct sockaddr *, socklen_t *);
    if (!real) real = (int (*)(int, struct sockaddr *, socklen_t *))dlsym(RTLD_NEXT, "getpeername");
    socklen_t cap = len ? *len : 0;
    int rc = real(fd, addr, len);
    if (rc == 0) unmap(addr, cap, len);
    return rc;
}

ssize_t sendto(int fd, const void *buf, size_t n, int flags, const struct sockaddr *addr, socklen_t len) {
    static ssize_t (*real)(int, const void *, size_t, int, const struct sockaddr *, socklen_t);
    if (!real) real = (ssize_t (*)(int, const void *, size_t, int, const struct sockaddr *, socklen_t))dlsym(RTLD_NEXT, "sendto");
    struct sockaddr_storage s;
    socklen_t m = remap(addr, len, &s, 0);
    return m ? real(fd, buf, n, flags, (struct sockaddr *)&s, m) : real(fd, buf, n, flags, addr, len);
}
