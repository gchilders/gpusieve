// fproots.h: roots of polynomials over F_p (p < 2^63), for gpusieve's factor base and special-q: the general routine
// (x^p - x mod f, then Cantor-Zassenhaus) and a fast path for binomials c_d x^d + c_0. Host code; tests/roots_test.cpp
// compares the two over every prime of a range.
#pragma once
#include <cstdint>
#include <vector>
#include <algorithm>
#include <numeric>
#include <utility>
#include "gs_port.h"
#include "gsc.h"

#define FP_MAXD 8               // largest degree handled (gpusieve's MAXD)

static uint64_t invmod(uint64_t a, uint64_t m)  // m need not be prime; gcd(a,m) = 1
{
	int64_t t = 0, nt = 1; int64_t r = (int64_t)m, nr = (int64_t)(a % m);
	while (nr) { int64_t q = r / nr, tmp = t - q * nt; t = nt; nt = tmp; tmp = r - q * nr; r = nr; nr = tmp; }
	return (uint64_t)(t < 0 ? t + (int64_t)m : t);
}

#if defined(_MSC_VER)
#define FP_NOINLINE __declspec(noinline)
#else
#define FP_NOINLINE __attribute__((noinline))
#endif

// a * b mod p for p >= 2^32, kept out of line on purpose: Apple clang 21 (arm64, -O2 and -O3) vectorizes the loops of
// Fp (rem, monic, ...) with this branch inline and drops it from the vector loop, so every product mod p > 2^32 came
// out wrong there (GCC is fine). A call it cannot vectorize keeps those loops scalar; the 128-bit remainder is a
// library call (__umodti3) anyway, and p < 2^32 still takes the inline branch.
FP_NOINLINE static uint64_t fp_mulbig(uint64_t a, uint64_t b, uint64_t p) { return gs_muladdmod(a, b, 0, p); }

// ---------------------------------------------------------------- polynomials over F_p (p < 2^63), for the roots of F
struct FPol { int deg = -1; uint64_t c[2 * FP_MAXD + 1]; };     // coefficients low to high; deg -1: the zero polynomial
struct Fp {
	uint64_t p;
	uint64_t mul(uint64_t a, uint64_t b) const { return p < (1ull << 32) ? a * b % p : fp_mulbig(a, b, p); }
	uint64_t add(uint64_t a, uint64_t b) const { uint64_t s = a + b; return s >= p ? s - p : s; }
	uint64_t sub(uint64_t a, uint64_t b) const { return a >= b ? a - b : a + (p - b); }
	void trim(FPol& f) const { while (f.deg >= 0 && f.c[f.deg] == 0) f.deg--; }
	void monic(FPol& f) const {
		if (f.deg < 0) return;
		uint64_t i = invmod(f.c[f.deg], p);
		for (int k = 0; k <= f.deg; k++) f.c[k] = mul(f.c[k], i);
	}
	void rem(FPol& r, const FPol& m) const {              // r mod m, m monic
		for (int k = r.deg; k >= m.deg; k--) {
			uint64_t t = r.c[k];
			if (t) for (int s = 0; s <= m.deg; s++) r.c[k - m.deg + s] = sub(r.c[k - m.deg + s], mul(t, m.c[s]));
		}
		if (r.deg >= m.deg) r.deg = m.deg - 1;
		trim(r);
	}
	FPol mulmod(const FPol& a, const FPol& b, const FPol& m) const {
		FPol r;
		if (a.deg < 0 || b.deg < 0) return r;
		r.deg = a.deg + b.deg;
		for (int k = 0; k <= r.deg; k++) r.c[k] = 0;
		for (int x = 0; x <= a.deg; x++) if (a.c[x]) for (int y = 0; y <= b.deg; y++) r.c[x + y] = add(r.c[x + y], mul(a.c[x], b.c[y]));
		rem(r, m);
		return r;
	}
	FPol powmod(const FPol& b, uint64_t e, const FPol& m) const {
		FPol r; r.deg = 0; r.c[0] = 1;
		if (m.deg == 0) { r.deg = -1; return r; }
		for (int bit = 63 - gsc::clz64(e); bit >= 0; bit--) { r = mulmod(r, r, m); if (e >> bit & 1) r = mulmod(r, b, m); }
		return r;
	}
	FPol gcd(FPol a, FPol b) const {
		trim(a); trim(b);
		while (b.deg >= 0) { monic(b); rem(a, b); std::swap(a, b); }
		monic(a);
		return a;
	}
	FPol divexact(FPol a, const FPol& m) const {          // a / m, m monic and dividing a
		FPol q; q.deg = a.deg - m.deg;
		for (int k = a.deg; k >= m.deg; k--) {
			uint64_t t = a.c[k]; q.c[k - m.deg] = t;
			if (t) for (int s = 0; s <= m.deg; s++) a.c[k - m.deg + s] = sub(a.c[k - m.deg + s], mul(t, m.c[s]));
		}
		return q;
	}
	void split(const FPol& g, std::vector<uint64_t>& out) const {   // g monic, a product of distinct linear factors; p odd
		if (g.deg <= 0) return;
		if (g.deg == 1) { out.push_back(g.c[0] ? p - g.c[0] : 0); return; }
		for (uint64_t a = 1;; a++) {                      // Cantor-Zassenhaus: gcd(g, (x+a)^((p-1)/2) - 1)
			FPol b; b.deg = 1; b.c[0] = a % p; b.c[1] = 1;
			FPol w = powmod(b, (p - 1) / 2, g);
			if (w.deg < 0) { w.deg = 0; w.c[0] = p - 1; } else w.c[0] = sub(w.c[0], 1);
			trim(w);
			FPol h = gcd(g, w);
			if (h.deg > 0 && h.deg < g.deg) { split(h, out); split(divexact(g, h), out); return; }
		}
	}
};

// ---------------------------------------------------------------- roots of a binomial c_d x^d + c_0 over F_p
// The multiplicative group of F_p is cyclic of order p - 1, so with a = -c_0/c_d and g = gcd(d, p - 1), x^d = a has
// roots iff a^((p-1)/g) = 1, and then exactly g of them: y w^k (k = 0 .. g-1) for one root y and a primitive g-th root of
// unity w. Most primes need only that one power instead of the general routine's x^p mod f (about 30 squarings of a
// degree-d polynomial), and the others a few more powers: x^8+1 at lim 2^30 took ~1000 CPU-seconds with the general
// routine alone. Every root found is checked (c_d y^d + c_0 = 0, g distinct roots); any failure falls back to it.

static uint64_t powm(const Fp& F, uint64_t b, uint64_t e)
{
	uint64_t r = 1;
	for (; e; e >>= 1) { if (e & 1) r = F.mul(r, b); b = F.mul(b, b); }
	return r;
}

// one r-th root of b (r prime, r | p - 1, b a nonzero r-th power) by Adleman-Manders-Miller: with p - 1 = r^s t,
// r not dividing t, x = b^alpha (r alpha = 1 mod t) has x^r = b e with e in the r-Sylow subgroup, which z = rho^t (rho
// not an r-th power) generates; e = z^L with r | L (Pohlig-Hellman), so (x z^(-L/r))^r = b
static bool fp_prime_root(const Fp& F, uint64_t b, uint64_t r, uint64_t& out)
{
	const uint64_t p = F.p;
	uint64_t t = p - 1, rs = 1; int s = 0;
	while (t % r == 0) { t /= r; rs *= r; s++; }
	if (s == 0) return false;
	const uint64_t x = powm(F, b, t == 1 ? 0 : invmod(r % t, t));
	const uint64_t e = F.mul(powm(F, x, r), invmod(b, p));          // x^r / b, of order dividing r^(s-1)
	uint64_t z = 0;
	for (uint64_t rho = 2; rho < p && rho < 100000; rho++)
		if (powm(F, rho, (p - 1) / r) != 1) { z = powm(F, rho, t); break; }
	if (!z) return false;
	const uint64_t gam = powm(F, z, rs / r), zi = invmod(z, p);    // gam: of order r
	uint64_t L = 0, rk = 1;                                           // e = z^L, digit by digit in base r
	for (int i = 0; i < s; i++, rk *= r) {
		const uint64_t h = powm(F, F.mul(e, powm(F, zi, L)), rs / rk / r);
		uint64_t l = 0, gl = 1;
		while (l < r && gl != h) { gl = F.mul(gl, gam); l++; }
		if (l == r) return false;
		L += l * rk;
	}
	if (L % r) return false;
	out = F.mul(x, powm(F, zi, L / r));
	return powm(F, out, r) == b;
}

static uint64_t least_prime_factor(uint64_t n) { for (uint64_t q = 2; q * q <= n; q++) if (n % q == 0) return q; return n; }

// one g-th root of b (g | p - 1, b a nonzero g-th power): an r-th root c of b for a prime r | g, taken among c, c u, ...
// c u^(r-1) (u of order r) so that it is a (g/r)-th power (y^(g/r) is one of them for any g-th root y), then on with g/r
static bool fp_root(const Fp& F, uint64_t b, uint64_t g, uint64_t& out)
{
	const uint64_t p = F.p;
	if (g == 1) { out = b; return true; }
	const uint64_t r = least_prime_factor(g), g2 = g / r;
	uint64_t c;
	if (!fp_prime_root(F, b, r, c)) return false;
	if (g2 == 1) { out = c; return true; }
	uint64_t u = 0;
	for (uint64_t h = 2; h < p && h < 100000; h++) { const uint64_t v = powm(F, h, (p - 1) / r); if (v != 1) { u = v; break; } }
	if (!u) return false;
	for (uint64_t k = 0; k < r; k++, c = F.mul(c, u))
		if (powm(F, c, (p - 1) / g2) == 1) return fp_root(F, c, g2, out);
	return false;
}

// the distinct roots of cd x^d + c0 in F_p, ascending (p >= 2048 prime, so odd and not dividing d <= FP_MAXD; cd, c0
// nonzero mod p); false if the computation did not check out (then the general routine is used)
static bool binomial_roots(const Fp& F, uint64_t cd, uint64_t c0, int d, std::vector<uint64_t>& out)
{
	const uint64_t p = F.p;
	out.clear();
	const uint64_t a = p - F.mul(c0, cd == 1 ? 1 : invmod(cd, p));   // x^d = a
	const uint64_t g = std::gcd((uint64_t)d, p - 1), m = (p - 1) / g;
	if (powm(F, a, m) != 1) return true;                              // no roots
	if (m == 1) return false;
	const uint64_t d1 = d / g;                                        // gcd(d1, m) = 1: b = a^(1/d1) is a g-th power
	const uint64_t b = powm(F, a, d1 == 1 ? 1 : invmod(d1 % m, m));
	uint64_t y;
	if (!fp_root(F, b, g, y)) return false;
	uint64_t w = 1;                                                   // of order exactly g
	if (g > 1) {
		w = 0;
		for (uint64_t h = 2; h < p && h < 100000 && !w; h++) {
			const uint64_t v = powm(F, h, m);
			bool prim = true;
			for (uint64_t n = g; n > 1; ) { const uint64_t q = least_prime_factor(n); if (powm(F, v, g / q) == 1) prim = false; while (n % q == 0) n /= q; }
			if (prim) w = v;
		}
		if (!w) return false;
	}
	for (uint64_t k = 0; k < g; k++, y = F.mul(y, w)) {
		if (F.add(F.mul(cd, powm(F, y, (uint64_t)d)), c0) != 0) { out.clear(); return false; }
		out.push_back(y);
	}
	std::sort(out.begin(), out.end());
	if (std::adjacent_find(out.begin(), out.end()) != out.end()) { out.clear(); return false; }
	return true;
}

// distinct roots in F_p of the polynomial with coefficients f[0..d] (reduced mod p), ascending; false if it is 0 mod p.
// A binomial mod p (only f[0] and f[d] nonzero) takes binomial_roots() unless general_only (for tests).
static bool roots_mod_p(const uint64_t* f, int d, uint64_t p, std::vector<uint64_t>& out, bool general_only = false)
{
	out.clear();
	Fp F{p}; FPol g; g.deg = d;
	for (int k = 0; k <= d; k++) g.c[k] = f[k];
	F.trim(g);
	if (g.deg < 0) return false;
	if (g.deg == 0) return true;
	if (p < 2048) {
		for (uint64_t x = 0; x < p; x++) {
			uint64_t v = 0;
			for (int k = g.deg; k >= 0; k--) v = (v * x + g.c[k]) % p;
			if (v == 0) out.push_back(x);
		}
		return true;
	}
	if (!general_only && g.deg >= 2 && g.c[0] != 0) {
		bool binomial = true;
		for (int k = 1; k < g.deg; k++) if (g.c[k]) { binomial = false; break; }
		if (binomial && binomial_roots(F, g.c[g.deg], g.c[0], g.deg, out)) return true;
		out.clear();
	}
	F.monic(g);
	FPol x; x.deg = 1; x.c[0] = 0; x.c[1] = 1;
	FPol h = F.powmod(x, p, g);                           // x^p - x mod g: its gcd with g is the product of the x - r
	for (int k = h.deg + 1; k <= 1; k++) h.c[k] = 0;
	if (h.deg < 1) h.deg = 1;
	h.c[1] = F.sub(h.c[1], 1);
	F.trim(h);
	F.split(F.gcd(g, h), out);
	std::sort(out.begin(), out.end());
	return true;
}
