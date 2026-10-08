// Exact multiplier for OCP FP8 (E4M3FN by default, E5M2 with EB=5, MB=2, BIAS=15, IEEE=1).
//
// Like the posit multiplier it does not round: the exact product goes to a
// wide fixed-point (Kulisch) accumulator. Output word layout as in mul_posit8.v,
// with class 3 = inf (E5M2 only) and class 2 = NaN (also for inf * 0).
module mul_fp8 #(
    parameter EB   = 4,
    parameter MB   = 3,
    parameter BIAS = 7,
    parameter IEEE = 0
) (
    input  wire [7:0]  a,
    input  wire [7:0]  b,
    output wire [23:0] word
);
    localparam PW = 2 * (MB + 1);              // width of the significand product

    wire za, zb, na, nb, ia, ib, sa, sb;
    wire signed [7:0] ea, eb;
    wire [MB:0] ma, mb;
    fp8_decode #(.EB(EB), .MB(MB), .BIAS(BIAS), .IEEE(IEEE)) da (
        .x(a), .is_zero(za), .is_nan(na), .is_inf(ia), .sign(sa), .scale(ea), .sig(ma));
    fp8_decode #(.EB(EB), .MB(MB), .BIAS(BIAS), .IEEE(IEEE)) db (
        .x(b), .is_zero(zb), .is_nan(nb), .is_inf(ib), .sign(sb), .scale(eb), .sig(mb));

    wire [PW-1:0] prod = ma * mb;
    wire          top  = prod[PW-1];
    // Left-align the product in 8 bits (E5M2's 6-bit product gets padded with zeros).
    wire [7:0]    sig  = top ? ({prod, 8'b0} >> PW) : ({prod, 8'b0} >> (PW - 1));
    // each operand is sig_x * 2^(e_x - MB); after left-aligning to 8 bits the
    // exponent correction is 6 (or 7 when the product is below 2.0) for any MB.
    wire signed [7:0] scale = ea + eb - (top ? 8'sd6 : 8'sd7);

    wire nan = na | nb | ((ia | ib) & (za | zb));
    assign word = nan     ? {5'b0, 2'd2, 17'b0} :
                  ia | ib ? {5'b0, 2'd3, sa ^ sb, 16'b0} :
                  za | zb ? {5'b0, 2'd1, 17'b0} :
                            {5'b0, 2'd0, sa ^ sb, scale, sig};
endmodule
