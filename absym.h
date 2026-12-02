// Symmetric sieved polynomials: stores of one pair per orbit, and the expansion back to every pair.
//
// F(a,b) = sum c_k a^k b^(d-k) can have two symmetries of its values (so of its smoothness):
//   even:  every odd c_k is 0, so F(-a,b) = F(a,b);
//   recip: c_k = c_(d-k) for every k, or c_k = -c_(d-k) for every k (one sign for all), and skew 1, so F(b,a) = +-F(a,b);
//   both:  e.g. x^8 + 1; the group {1, a->-a, swap, both} has orbits of up to 4 pairs.
// For an affine root r of F mod q, the lattice of (q, r) maps onto that of (q, -r) by (a,b) -> (-a,b) and onto that of
// (q, 1/r) by (a,b) -> (b,a). gpusieve therefore sieves only the special-q roots that are the least of their orbit
// {r, -r, 1/r, -1/r}, and writes each pair in its canonical form:
//   even:  (|a|, b)
//   recip: (a, b) with |a| >= b (else (sgn(a)*b, |a|))
//   both:  (max(|a|,b), min(|a|,b))
// (and (0,1) as it is, since its swap (1,0) is no pair). The sieve region of a special-q is not exactly the image of its
// partners' regions (J also depends on the other, dummy side's values, e.g. 2a - b, which have no such symmetry), so a
// symmetric run finds a slightly different set of orbits than a full one: in tests up to 0.9% of the orbits differ each
// way, for a net change of -0.2% to +0.02% of the pairs. The store's .ab header records the symmetry in bits 1-2 of its
// flags word (bit 0 is NFS_factory's "validated"); .gsc files in bits 8-9 of their logI word, with version 2. absort
// sorts and deduplicates the canonical forms, and abexpand writes every pair of each orbit (with b < 2^32, each once)
// for NFS_factory, so a store of one pair per orbit gives the relations of the full store.
#pragma once
#include <cstdint>
#include <cmath>
#include <string>
#include <vector>

namespace absym {

enum : uint32_t { NONE = 0, EVEN = 1, RECIP = 2, BOTH = 3 };

const uint32_t FLAG_SHIFT = 1, FLAG_MASK = 3u << FLAG_SHIFT;   // in the .ab header's flags word
inline uint32_t from_flags(uint32_t flags) { return (flags & FLAG_MASK) >> FLAG_SHIFT; }
inline uint32_t to_flags(uint32_t sym) { return (sym & 3) << FLAG_SHIFT; }
inline const char* name(uint32_t sym) { static const char* n[] = { "none", "even", "recip", "both" }; return n[sym & 3]; }
inline int parse_name(const std::string& s)
{
	for (uint32_t k = 0; k < 4; k++) if (s == name(k)) return (int)k;
	return -1;
}

// an integer's decimal string ([+-]digits, blanks around it) as "-"? digits without "+" or leading zeros ("0" for zero);
// "" if it is not an integer (e.g. "1.0", "1e3"), so that no symmetry is detected from it
inline std::string norm(const std::string& s)
{
	size_t k = s.find_first_not_of(" \t\r\n"), e = s.find_last_not_of(" \t\r\n");
	if (k == std::string::npos) return "";
	bool neg = false;
	if (s[k] == '+' || s[k] == '-') neg = s[k++] == '-';
	if (k > e) return "";
	std::string d;
	for (; k <= e; k++) {
		if (s[k] < '0' || s[k] > '9') return "";
		if (!(d.empty() && s[k] == '0')) d += s[k];
	}
	if (d.empty()) return "0";
	return neg ? "-" + d : d;
}
inline std::string negate(const std::string& n) { return n == "0" ? n : n[0] == '-' ? n.substr(1) : "-" + n; }

// The symmetry of F with coefficients c[0..d] (decimal strings) and the sieve region's skew.
inline uint32_t detect(const std::vector<std::string>& c, double skew)
{
	const int d = (int)c.size() - 1;
	if (d < 2) return NONE;
	std::vector<std::string> n;
	for (const std::string& s : c) { n.push_back(norm(s)); if (n.back().empty()) return NONE; }
	bool even = true;
	for (int k = 1; k <= d; k += 2) if (n[k] != "0") even = false;
	bool recip = false;
	if (std::fabs(skew - 1.0) < 1e-9) {
		bool same = true, opp = true;
		for (int k = 0; k <= d; k++) {
			if (n[k] != n[d - k]) same = false;
			if (n[k] != negate(n[d - k])) opp = false;
		}
		recip = same || opp;
	}
	return (even ? EVEN : 0) | (recip ? RECIP : 0);
}

// The canonical form of the pair (a, b), b > 0, in place. False if it has no b in 1 .. 2^32 - 1 (the pair is dropped).
inline bool canon(uint32_t sym, int64_t& a, int64_t& b)
{
	if (sym & EVEN) a = a < 0 ? -a : a;
	if (sym & RECIP) {
		const int64_t m = a < 0 ? -a : a;
		if (m < b && a != 0) { const int64_t na = a < 0 ? -b : b; b = m; a = na; }
	}
	return b > 0 && b < ((int64_t)1 << 32);
}

// The pairs of the orbit of (a, b) (any member), normalized to b > 0, with b < 2^32 and each once: up to 4 into out.
inline int expand(uint32_t sym, int64_t a, int64_t b, int64_t out[4][2])
{
	int n = 0;
	auto add = [&](int64_t x, int64_t y) {
		if (y < 0) { x = -x; y = -y; }
		if (y <= 0 || y >= ((int64_t)1 << 32)) return;
		for (int t = 0; t < n; t++) if (out[t][0] == x && out[t][1] == y) return;
		out[n][0] = x; out[n][1] = y; n++;
	};
	add(a, b);
	if (sym & EVEN) add(-a, b);
	if (sym & RECIP) add(b, a);
	if (sym == BOTH) add(-b, a);
	return n;
}

}  // namespace absym
