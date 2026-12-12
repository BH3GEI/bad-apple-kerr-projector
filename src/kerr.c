// Kerr null-geodesic ray tracer (Boyer-Lindquist, G=c=M=1).
// Backward rays from a ZAMO camera at (r_o, th_o, phi=0), integrated in Mino time with the
// separable super-Hamiltonian  K = 1/2 [ Delta p_r^2 + p_th^2 - P^2/Delta + (L/sin th - a sin th)^2 ],
// P = r^2 + a^2 - a L  (E = 1).  K = Sigma*H = 0 on null rays.  Dormand-Prince 5(4) adaptive steps.
// Scene: optically thick geometrically thin Keplerian disk (r_isco..r_out, equatorial plane) and an
// opaque flat screen (the Bad Apple frame) perpendicular to the line of sight at distance D behind the hole.
//
// usage:
//   kerr map  a th_deg r_o D r_out W H fov_half_y ss out.bin     -> per-subsample records (see Rec)
//   kerr edge a th_deg r_o                                         -> shadow edges along screen axes (bisection)
//   kerr ray  a th_deg r_o X Y                                     -> single ray diagnostics
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <dispatch/dispatch.h>

typedef struct { double a, tho, ro, D, rout, rh, risco; double ox, oz, exx, exy, exz, eyx, eyz; } Scene;
typedef struct { float u, v, rd, g, rd2, g2; uint8_t type, ncross, nturn, ndisk; float kerr; } Rec;  // type: 0 hole 1 screen 3 sky; ndisk = # disk crossings (first two stored)

static inline void rhs(const Scene *S, double L, const double *y, double *f) {
    double a = S->a, r = y[0], th = y[1], pr = y[3], pt = y[4];
    double s = sin(th), c = cos(th);
    if (fabs(s) < 1e-12) s = s < 0 ? -1e-12 : 1e-12;
    double D = r * r - 2 * r + a * a, Dp = 2 * r - 2;
    double P = r * r + a * a - a * L;
    double W = L / s - a * s;
    f[0] = D * pr;
    f[1] = pt;
    f[2] = a * P / D + L / (s * s) - a;
    f[3] = -0.5 * Dp * pr * pr + 2 * r * P / D - P * P * Dp / (2 * D * D);
    f[4] = W * (L * c / (s * s) + a * c);
}

static inline double Kham(const Scene *S, double L, const double *y) {
    double a = S->a, r = y[0], s = sin(y[1]);
    double D = r * r - 2 * r + a * a, P = r * r + a * a - a * L, W = L / s - a * s;
    return 0.5 * (D * y[3] * y[3] + y[4] * y[4] - P * P / D + W * W);
}

static inline void cart(const Scene *S, const double *y, double *x) {
    double R = sqrt(y[0] * y[0] + S->a * S->a), s = sin(y[1]);
    x[0] = R * s * cos(y[2]); x[1] = R * s * sin(y[2]); x[2] = y[0] * cos(y[1]);
}

static void init_scene(Scene *S, double a, double thdeg, double ro, double D, double rout) {
    S->a = a; S->tho = thdeg * M_PI / 180; S->ro = ro; S->D = D; S->rout = rout;
    S->rh = 1 + sqrt(1 - a * a);
    double Z1 = 1 + cbrt(1 - a * a) * (cbrt(1 + a) + cbrt(1 - a)), Z2 = sqrt(3 * a * a + Z1 * Z1);
    S->risco = 3 + Z2 - sqrt((3 - Z1) * (3 + Z1 + 2 * Z2));
    S->ox = sin(S->tho); S->oz = cos(S->tho);                      // observer direction
    S->exx = 0; S->exy = 1; S->exz = 0;                            // screen x = phi-hat at observer
    S->eyx = -cos(S->tho); S->eyz = sin(S->tho);                   // screen y = -theta-hat (north up)
}

// Trace one ray with tangent-plane screen coordinates (X, Y) (radians-ish, gnomonic).
static void trace(const Scene *S, double X, double Y, Rec *out, int verbose) {
    double a = S->a, r = S->ro, th = S->tho;
    double s = sin(th), c = cos(th);
    double Sg = r * r + a * a * c * c, Dl = r * r - 2 * r + a * a, A = (r * r + a * a) * (r * r + a * a) - a * a * Dl * s * s;
    double nrm = sqrt(1 + X * X + Y * Y);
    double nr = -1 / nrm, nph = X / nrm, nth = -Y / nrm;
    double alpha = sqrt(Sg * Dl / A), om = 2 * a * r / A, gpp = A * s * s / Sg;
    double pph = sqrt(gpp) * nph, prr = sqrt(Sg / Dl) * nr, pth = sqrt(Sg) * nth;
    double E = alpha + om * pph;
    double L = pph / E;
    double y[5] = { r, th, 0, prr / E, pth / E };
    double gobs = (1 - om * L) / alpha;   // (-p.u_ZAMO) at the camera, with E=1
    double K0scale = 0.5 * (Dl * y[3] * y[3] + y[4] * y[4]) + 1e-300;
    memset(out, 0, sizeof *out);
    out->type = 3;
    double h = -1e-3 / r;  // Mino time step sign: backward rays go inward initially; K sign convention: use forward param, initial dr<0
    h = fabs(h);
    double xc[3]; cart(S, y, xc);
    double sp = xc[0] * S->ox + xc[2] * S->oz;
    double Rfar = 2 * (S->ro + S->D);
    int ncross = 0, nturn = 0; double prev_pr = y[3];
    double maxK = 0;
    const double rtol = 1e-10, atol = 1e-12;
    for (int it = 0; it < 200000; it++) {
        double k1[5], k2[5], k3[5], k4[5], k5[5], k6[5], k7[5], yt[5], yn[5];
        rhs(S, L, y, k1);
        for (int i = 0; i < 5; i++) yt[i] = y[i] + h * (k1[i] / 5);
        rhs(S, L, yt, k2);
        for (int i = 0; i < 5; i++) yt[i] = y[i] + h * (3 * k1[i] / 40 + 9 * k2[i] / 40);
        rhs(S, L, yt, k3);
        for (int i = 0; i < 5; i++) yt[i] = y[i] + h * (44 * k1[i] / 45 - 56 * k2[i] / 15 + 32 * k3[i] / 9);
        rhs(S, L, yt, k4);
        for (int i = 0; i < 5; i++) yt[i] = y[i] + h * (19372 * k1[i] / 6561 - 25360 * k2[i] / 2187 + 64448 * k3[i] / 6561 - 212 * k4[i] / 729);
        rhs(S, L, yt, k5);
        for (int i = 0; i < 5; i++) yt[i] = y[i] + h * (9017 * k1[i] / 3168 - 355 * k2[i] / 33 + 46732 * k3[i] / 5247 + 49 * k4[i] / 176 - 5103 * k5[i] / 18656);
        rhs(S, L, yt, k6);
        for (int i = 0; i < 5; i++) yn[i] = y[i] + h * (35 * k1[i] / 384 + 500 * k3[i] / 1113 + 125 * k4[i] / 192 - 2187 * k5[i] / 6784 + 11 * k6[i] / 84);
        rhs(S, L, yn, k7);
        double err = 0;
        for (int i = 0; i < 5; i++) {
            double e = h * (71 * k1[i] / 57600 - 71 * k3[i] / 16695 + 71 * k4[i] / 1920 - 17253 * k5[i] / 339200 + 22 * k6[i] / 525 - k7[i] / 40);
            double sc = atol + rtol * fmax(fabs(y[i]), fabs(yn[i]));
            if (i == 1 || i == 2) sc = atol + rtol * 10;
            double q = fabs(e) / sc; if (q > err) err = q;
        }
        if (!(err <= 1.0) && h > 1e-14) {
            double fac = 0.9 * pow(err, -0.2); if (!(fac > 0.1)) fac = 0.1; if (fac > 0.9) fac = 0.9;
            h *= fac; continue;
        }
        // accepted step y -> yn
        double xn[3]; cart(S, yn, xn);
        double spn = xn[0] * S->ox + xn[2] * S->oz;
        // equatorial crossing -> disk
        double e0 = y[1] - M_PI / 2, e1 = yn[1] - M_PI / 2;
        if ((e0 < 0) != (e1 < 0)) {
            ncross++;
            double f = e0 / (e0 - e1);
            double rc = y[0] + f * (yn[0] - y[0]);
            if (rc >= S->risco && rc <= S->rout) {   // semi-transparent thin emitting layer: record, keep going
                double x = sqrt(rc), ut = (rc * x + a) / (pow(rc, 0.75) * sqrt(rc * x - 3 * x + 2 * a));
                double Om = 1 / (rc * x + a);
                double g = gobs / (ut * (1 - Om * L));  // g = nu_obs/nu_em = (p.u_obs)/(p.u_em)
                if (out->ndisk == 0) { out->rd = rc; out->g = g; } else if (out->ndisk == 1) { out->rd2 = rc; out->g2 = g; }
                if (out->ndisk < 255) out->ndisk++;
                if (verbose) fprintf(stderr, "disk r=%.5f g=%.5f it=%d\n", rc, g, it);
            }
        }
        if ((prev_pr < 0) != (yn[3] < 0)) nturn++;
        prev_pr = yn[3];
        // screen crossing
        if (sp > -S->D && spn <= -S->D) {
            double f = (sp + S->D) / (sp - spn);
            double px = xc[0] + f * (xn[0] - xc[0]), py = xc[1] + f * (xn[1] - xc[1]), pz = xc[2] + f * (xn[2] - xc[2]);
            out->type = 1;
            out->u = px * S->exx + py * S->exy + pz * S->exz;
            out->v = px * S->eyx + pz * S->eyz;
            out->ncross = ncross; out->nturn = nturn; out->kerr = maxK;
            if (verbose) fprintf(stderr, "screen u=%.6f v=%.6f it=%d ncross=%d\n", out->u, out->v, it, ncross);
            return;
        }
        double Kn = fabs(Kham(S, L, yn)) / K0scale; if (Kn > maxK) maxK = Kn;
        memcpy(y, yn, sizeof y); memcpy(xc, xn, sizeof xc); sp = spn;
        if (y[0] < S->rh * 1.01) { out->type = 0; out->ncross = ncross; out->kerr = maxK; if (verbose) fprintf(stderr, "hole it=%d\n", it); return; }
        if (y[0] > Rfar) {
            // flat-space straight-line extrapolation (|deflection error| ~ M/Rfar)
            double d[5]; rhs(S, L, y, d);
            double R = sqrt(y[0] * y[0] + a * a), st = sin(y[1]), ct = cos(y[1]), sp_ = sin(y[2]), cp = cos(y[2]);
            double dR = y[0] / R * d[0];
            double vx = dR * st * cp + R * ct * cp * d[1] - R * st * sp_ * d[2];
            double vy = dR * st * sp_ + R * ct * sp_ * d[1] + R * st * cp * d[2];
            double vz = d[0] * ct - y[0] * st * d[1];
            double vs = vx * S->ox + vz * S->oz;
            if (vs < 0) {
                double t = (-S->D - sp) / vs;
                double px = xc[0] + t * vx, py = xc[1] + t * vy, pz = xc[2] + t * vz;
                out->type = 1; out->u = px * S->exx + py * S->exy + pz * S->exz; out->v = px * S->eyx + pz * S->eyz;
            } else out->type = 3;
            out->ncross = ncross; out->nturn = nturn; out->kerr = maxK;
            if (verbose) fprintf(stderr, "far type=%d it=%d\n", out->type, it);
            return;
        }
        double fac = err > 0 ? 0.9 * pow(err, -0.2) : 5; if (fac > 5) fac = 5; if (fac < 0.2) fac = 0.2;
        h *= fac;
    }
    out->type = 0; out->kerr = maxK;  // did not resolve (orbit trapped) -> treat as captured
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "see header\n"); return 1; }
    Scene S;
    if (!strcmp(argv[1], "ray")) {
        init_scene(&S, atof(argv[2]), atof(argv[3]), atof(argv[4]), 34, 12);
        Rec R; trace(&S, atof(argv[5]), atof(argv[6]), &R, 1);
        printf("type=%d u=%.6f v=%.6f rd=%.5f g=%.5f ncross=%d K=%.3e\n", R.type, R.u, R.v, R.rd, R.g, R.ncross, R.kerr);
        return 0;
    }
    if (!strcmp(argv[1], "edge")) {
        double a = atof(argv[2]), ro = atof(argv[4]);
        init_scene(&S, a, atof(argv[3]), ro, 1e9, 0);  // screen at infinity, no disk: pure shadow
        S.risco = 1e9;
        // along +X, -X (Y=0) and +Y, -Y (X=0); and a full contour of 72 directions
        int nd = argc > 5 ? atoi(argv[5]) : 4;
        for (int k = 0; k < nd; k++) {
            double ang = 2 * M_PI * k / nd, cx = cos(ang), cy = sin(ang);
            double lo = 0, hi = 12.0 / ro;  // lo captured, hi escapes
            for (int i = 0; i < 60; i++) {
                double m = 0.5 * (lo + hi); Rec R; trace(&S, m * cx, m * cy, &R, 0);
                if (R.type == 0) lo = m; else hi = m;
            }
            double b = 0.5 * (lo + hi);
            printf("%.6f %.10f %.10f\n", ang, b * cx * ro, b * cy * ro);
        }
        return 0;
    }
    if (!strcmp(argv[1], "map")) {
        double a = atof(argv[2]), th = atof(argv[3]), ro = atof(argv[4]), D = atof(argv[5]), rout = atof(argv[6]);
        int W = atoi(argv[7]), H = atoi(argv[8]); double fy = atof(argv[9]); int ss = atoi(argv[10]);
        const char *fn = argv[11];
        init_scene(&S, a, th, ro, D, rout);
        double pix = 2 * tan(fy) / H;  // tangent-plane units per pixel
        size_t n = (size_t)W * H * ss * ss;
        Rec *buf = calloc(n, sizeof(Rec));
        fprintf(stderr, "map %dx%d ss=%d rays=%zu rh=%.5f risco=%.5f pix=%.3e\n", W, H, ss, n, S.rh, S.risco, pix);
        __block int done = 0;
        dispatch_apply(H, dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0), ^(size_t j) {
            for (int i = 0; i < W; i++)
                for (int q = 0; q < ss; q++) for (int p = 0; p < ss; p++) {
                    double X = (i + (p + 0.5) / ss - W * 0.5) * pix;
                    double Y = (H * 0.5 - j - (q + 0.5) / ss) * pix;
                    trace(&S, X, Y, &buf[(((size_t)j * W + i) * ss + q) * ss + p], 0);
                }
            int d = __sync_add_and_fetch(&done, 1);
            if (d % 100 == 0) fprintf(stderr, "rows %d/%d\n", d, H);
        });
        FILE *f = fopen(fn, "wb"); fwrite(buf, sizeof(Rec), n, f); fclose(f);
        return 0;
    }
    return 1;
}
