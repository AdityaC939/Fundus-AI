// Picks the multiplier for the number format this bitstream is built for.
// Exactly one of FMT_INT8 / FMT_POSIT8 / FMT_E4M3 / FMT_E5M2 must be defined
// (the build and simulation scripts pass it with -D).
//
// INJECT_FAULT flips one output bit for the single input pair (0x5A, 0x3C).
// Build it once per format and check the LED turns red: that proves the
// self-test can actually fail, so a green LED means something.
module mul_fmt (
    input  wire [7:0]  a,
    input  wire [7:0]  b,
    output wire [23:0] word
);
    wire [23:0] w;
`ifdef FMT_INT8
    mul_int8 u (.a(a), .b(b), .word(w));
`elsif FMT_POSIT8
    mul_posit8 u (.a(a), .b(b), .word(w));
`elsif FMT_E4M3
    mul_fp8 #(.EB(4), .MB(3), .BIAS(7), .IEEE(0)) u (.a(a), .b(b), .word(w));
`elsif FMT_E5M2
    mul_fp8 #(.EB(5), .MB(2), .BIAS(15), .IEEE(1)) u (.a(a), .b(b), .word(w));
`else
    initial $error("define one of FMT_INT8, FMT_POSIT8, FMT_E4M3, FMT_E5M2");
`endif

`ifdef INJECT_FAULT
    assign word = w ^ {23'b0, (a == 8'h5A) && (b == 8'h3C)};
`else
    assign word = w;
`endif
endmodule
