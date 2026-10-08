/* Cross-check harness: posit<n,2> conversions by the reference SoftPosit library.
 *
 *   ./harness dec N        -> prints the double value of every N-bit code (one per line)
 *   ./harness enc N < xs   -> reads doubles, prints the N-bit code SoftPosit rounds each to
 *
 * Build (see python/tests/test_formats.py):
 *   gcc -O2 softposit_harness.c -I$SP/source/include -I$SP/build/Linux-x86_64-GCC $SP/libsoftposit.a -lm
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "softposit.h"

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    int n = atoi(argv[2]);
    if (strcmp(argv[1], "dec") == 0) {
        for (unsigned c = 0; c < (1u << n); c++) {
            posit_2_t p;
            p.v = (uint32_t)c << (32 - n);
            printf("%.17g\n", convertPX2ToDouble(p));
        }
        return 0;
    }
    double x;
    while (scanf("%lf", &x) == 1) {
        posit_2_t p = convertDoubleToPX2(x, n);
        printf("%u\n", (unsigned)(p.v >> (32 - n)));
    }
    return 0;
}
