// Decoder for small floating-point formats (OCP FP8 E4M3FN / E5M2).
//
// Bit layout:  s | exponent (EB bits) | mantissa (MB bits)
//   normal    (e != 0): value = 1.m * 2^(e - BIAS)
//   subnormal (e == 0): value = 0.m * 2^(1 - BIAS)
// Specials:
//   IEEE = 1 (E5M2):   e all-ones -> inf (m == 0) or NaN (m != 0)
//   IEEE = 0 (E4M3FN): no inf; only e all-ones AND m all-ones is NaN
//
// Outputs: |value| = sig * 2^(scale - MB), with sig normalised so its top bit
// (bit MB) is 1, also for subnormals. Meaningless for zero / NaN / inf.
module fp8_decode #(
    parameter EB   = 4,
    parameter MB   = 3,
    parameter BIAS = 7,
    parameter IEEE = 0
) (
    input  wire [7:0]        x,
    output wire              is_zero,
    output wire              is_nan,
    output wire              is_inf,
    output wire              sign,
    output reg signed [7:0]  scale,
    output reg  [MB:0]       sig
);
    wire [EB-1:0] e = x[MB+EB-1:MB];
    wire [MB-1:0] m = x[MB-1:0];
    wire e_max = &e;

    assign sign    = x[7];
    assign is_zero = (e == 0) && (m == 0);
    assign is_nan  = IEEE ? (e_max && (m != 0)) : (e_max && (&m));
    assign is_inf  = IEEE ? (e_max && (m == 0)) : 1'b0;

    integer i, j;
    always @* begin
        if (e != 0) begin
            sig   = {1'b1, m};
            scale = $signed({1'b0, e}) - BIAS;
        end else begin
            // Subnormal: shift the mantissa up until its leading 1 sits at bit MB.
            j = 0;
            for (i = 0; i < MB; i = i + 1)
                if (m[i]) j = i;                       // position of the leading 1
            sig   = {1'b0, m} << (MB - j);
            scale = 1 - BIAS - MB + j;
        end
    end
endmodule
