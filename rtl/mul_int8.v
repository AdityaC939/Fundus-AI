// Signed 8-bit x 8-bit multiplier.
//
// The Tang Nano 1K's GW1NZ-1 has no hardware multiplier (DSP) blocks, so the
// synthesizer builds this out of LUTs. Its LUT count is the int8 cost figure.
//
// word[15:0] = a*b as 16-bit two's complement; word[23:16] = 0.
module mul_int8 (
    input  wire [7:0]  a,
    input  wire [7:0]  b,
    output wire [23:0] word
);
    wire signed [15:0] p = $signed(a) * $signed(b);
    assign word = {8'b0, p};
endmodule
