// Exact multiplier for posit<8,2>.
//
// Posit products are not rounded here: the exact product goes to the quire
// (the posit standard's exact accumulator), so the multiplier only has to
// multiply two 4-bit significands and add two scales.
//
// Output word (same layout for all non-integer formats, see python/fundus/golden.py):
//   [18:17] class  0 normal, 1 zero, 2 NaR
//   [16]    sign
//   [15:8]  scale  (signed)          |a*b| = sig * 2^scale
//   [7:0]   sig    (top bit set)
module mul_posit8 (
    input  wire [7:0]  a,
    input  wire [7:0]  b,
    output wire [23:0] word
);
    wire za, zb, na, nb, sa, sb;
    wire signed [6:0] ea, eb;
    wire [3:0] ma, mb;
    posit8_decode da (.p(a), .is_zero(za), .is_nar(na), .sign(sa), .scale(ea), .sig(ma));
    posit8_decode db (.p(b), .is_zero(zb), .is_nar(nb), .sign(sb), .scale(eb), .sig(mb));

    wire [7:0] prod = ma * mb;                  // 1.fff * 1.fff -> 64 .. 225
    wire       top  = prod[7];                  // product >= 2.0 ?
    wire [7:0] sig  = top ? prod : {prod[6:0], 1'b0};
    // each operand is sig_x * 2^(e_x - 3), so the product is prod * 2^(ea + eb - 6)
    wire signed [7:0] scale = ea + eb - (top ? 8'sd6 : 8'sd7);

    assign word = na | nb ? {5'b0, 2'd2, 17'b0} :
                  za | zb ? {5'b0, 2'd1, 17'b0} :
                            {5'b0, 2'd0, sa ^ sb, scale, sig};
endmodule
