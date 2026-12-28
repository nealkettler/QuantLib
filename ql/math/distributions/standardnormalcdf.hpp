/* -*- mode: c++; tab-width: 4; indent-tabs-mode: nil; c-basic-offset: 4 -*- */

/*
 Copyright (C) 2000, 2001, 2002, 2003 RiskMap srl
 Copyright (C) 2002, 2003 Ferdinando Ametrano
 Copyright (C) 2008 StatPro Italia srl
 Copyright (C) 2010 Kakhkhor Abdijalilov

 This file is part of QuantLib, a free-software/open-source library
 for financial quantitative analysts and developers - http://quantlib.org/

 QuantLib is free software: you can redistribute it and/or modify it
 under the terms of the QuantLib license.  You should have received a
 copy of the license along with this program; if not, please email
 <quantlib-dev@lists.sf.net>. The license is also available online at
 <https://www.quantlib.org/license.shtml>.

 This program is distributed in the hope that it will be useful, but WITHOUT
 ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
 FOR A PARTICULAR PURPOSE.  See the license for more details.
*/

/*! \file standardnormalcdf.hpp
    \brief Internal standard-normal evaluator shared by distribution and pricing code
*/

#ifndef quantlib_standard_normal_cdf_hpp
#define quantlib_standard_normal_cdf_hpp

#include <ql/math/distributions/normaldistribution.hpp>
#include <ql/mathconstants.hpp>
#include <cfloat>
#include <cmath>
#include <limits>
#include <type_traits>

namespace QuantLib::detail {

// MSVC and clang-cl can lower std::fma without defining FP_FAST_FMA.
// On x64, clang-cl can target AVX2 with FMA disabled, so check __FMA__
// explicitly. Keep the Windows fast path in precise mode without implicit
// contraction, which can change rounding in downstream pricing code.
#if defined(_MSC_VER) && defined(_M_X64) && !defined(_M_ARM64EC) && \
    defined(_M_FP_PRECISE) && !defined(_M_FP_CONTRACT) && \
    ((defined(__clang__) && __clang_major__ >= 19 && defined(__FMA__)) || \
     (!defined(__clang__) && _MSC_VER >= 1944 && defined(__AVX2__)))
#    define QL_DETAIL_WINDOWS_FMA
#endif

#if (defined(FP_FAST_FMA) || defined(QL_DETAIL_WINDOWS_FMA)) && \
    !defined(__FAST_MATH__) && !defined(_M_FP_FAST) && !defined(_M_FP_STRICT) && \
    !(defined(_MSC_VER) && defined(_M_FP_CONTRACT)) && FLT_RADIX == 2 && \
    FLT_EVAL_METHOD == 0 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 && DBL_MIN_EXP == -1021
namespace normal_cdf {

    // Split [-3, 3] into 96 cells of width 1/16. The dyadic grid makes
    // indexing cheap. Degree seven on this grid keeps the central absolute
    // error below 5e-16 with the binary64 evaluation order below.
    // The extra row holds the value at the right endpoint (t = 0).
    static_assert(std::numeric_limits<unsigned>::digits >= 32);
    constexpr int degree = 7;
    constexpr unsigned cells = 96;
    constexpr double left = -3.0;
    constexpr double right = 3.0;
    struct Table {
        double row[cells + 1][degree + 1];
    };

    constexpr Table makeTable() {
        constexpr double h = 0.0625;
        // Seed the recurrence with the normal CDF and density at -3.
        double y = 0.0013498980316300928;
        double slope = 0.0044318484119380075;
        Table result{};
        for (unsigned i = 0; i < cells; ++i) {
            auto& row = result.row[i];
            row[0] = y;
            const double x = left + i * h;
            double previous = 0.0;
            double term = slope, mass = 0.0, change = 0.0;
            // Write F'(x + h*t) as a series in t. From F''(x) = -x F'(x),
            // k a[k] = -h (x a[k-1] + h a[k-2]). Integrating gives
            // h a[k-1]/k for the coefficient of t^k in F(x + h*t).
            // Carry 14 terms for the step to the next cell to limit drift.
            for (int k = 1; k <= 14; ++k) {
                const double u = h * term / k;
                mass += u;
                if (k < degree)
                    row[k] = u;
                // Cancel the degree-eight term by subtracting u*t^4*(t-1)^4.
                // This preserves both endpoint values and the first three
                // derivatives there. The t^7 coefficient is set below.
                if (k == 8) {
                    row[6] -= 6 * u;
                    row[5] += 4 * u;
                    row[4] -= u;
                }
                const double next = h * (-x * term - h * previous) / k;
                previous = term;
                term = next;
                change += term;
            }
            slope += change;
            y += mass;
            if (left + (i + 1) * h == 0.0)
                y = 0.5; // f(0)
            if (i + 1 == cells)
                y = 0.9986501019683699; // f(right)

            // Interpolate the rounded endpoint shared with the next row.
            row[degree] = y - row[0];
            for (int k = 1; k < degree; ++k)
                row[degree] -= row[k];
        }
        result.row[cells][0] = y;
        return result;
    }

    inline double tail(double z) {
        if (z < 0.0 && 0.5 * z * z >= 690.0)
            return 0.0;
        if (z >= 8.3)
            return 1.0;
        return 0.5 * std::erfc(-z * M_SQRT_2);
    }

    inline double evaluate(double x) {
        static constexpr auto table = makeTable();
        if (!(std::abs(x) <= right)) {
            const double p = tail(x);
            // Keep each tail on its side of the shared rounded endpoint.
            if (x < left && p > table.row[0][0])
                return table.row[0][0];
            if (x > right && p < table.row[cells][0])
                return table.row[cells][0];
            return p;
        }
        // Map [-3, 3] to [16, 112]. The integer part selects a row and
        // the fractional part is its local coordinate. Evaluate the two
        // independent coefficient groups in parallel before combining them.
        const double z = std::fma(x, 16.0, 64.0);
        const auto index = static_cast<unsigned>(z);
        const double t = z - std::floor(z);
        const auto& c = table.row[index - 16U];
        const double low = std::fma(std::fma(std::fma(c[4], t, c[3]), t, c[2]), t, c[1]);
        const double high = std::fma(std::fma(c[7], t, c[6]), t, c[5]);
        const double power = t * t * t * t;
        return std::fma(std::fma(high, power, low), t, c[0]);
    }

    struct Evaluator {
        double operator()(double x) const { return evaluate(x); }
    };
} // namespace normal_cdf

    constexpr bool useFastNormalCdf = std::is_same_v<Real, double>;
    using StandardNormalCdf =
        std::conditional_t<useFastNormalCdf, normal_cdf::Evaluator, CumulativeNormalDistribution>;
#else
    constexpr bool useFastNormalCdf = false;
    using StandardNormalCdf = CumulativeNormalDistribution;
#endif

#undef QL_DETAIL_WINDOWS_FMA

} // namespace QuantLib::detail

#endif
