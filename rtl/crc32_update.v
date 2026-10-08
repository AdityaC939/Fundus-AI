// CRC-32 update, purely combinational.
//
// Folds one W-bit data word into the running CRC, MSB first.
// Polynomial 0x04C11DB7, no bit reflection, no final XOR (CRC-32/MPEG-2 style).
// The Python twin is fundus.golden.crc32_update; keep the two identical.
//
// Hardware note: the for-loop is unrolled by the synthesizer into a network
// of XOR gates, so the whole word is absorbed in one clock cycle.
module crc32_update #(
    parameter W = 24
) (
    input  wire [31:0]  crc_in,
    input  wire [W-1:0] data,
    output reg  [31:0]  crc_out
);
    integer i;
    reg fb;
    always @* begin
        crc_out = crc_in;
        for (i = W - 1; i >= 0; i = i - 1) begin
            fb      = crc_out[31] ^ data[i];
            crc_out = {crc_out[30:0], 1'b0} ^ (fb ? 32'h04C11DB7 : 32'h0);
        end
    end
endmodule
