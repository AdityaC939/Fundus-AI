// Decoder for posit<8,2> (Posit Standard 2022: 8 bits, es = 2).
//
// Bit layout of a positive posit:  s | regime (run of equal bits + terminator) | e1 e0 | f...
//   value = 2^(4k + e) * 1.f        where k comes from the regime run length.
// Negative posits are the two's complement of the positive one.
//
// Outputs:  |value| = sig * 2^(scale - 3),  sig = 1fff in binary (8..15).
// sig/scale are meaningless when is_zero or is_nar is set.
module posit8_decode (
    input  wire [7:0]        p,
    output wire              is_zero,
    output wire              is_nar,
    output wire              sign,
    output reg signed [6:0]  scale,   // 4k + e, range -24 .. +24
    output reg  [3:0]        sig
);
    assign is_zero = (p == 8'h00);
    assign is_nar  = (p == 8'h80);
    assign sign    = p[7];

    wire [7:0] mag  = sign ? (~p + 8'd1) : p;   // absolute value (two's complement)
    wire [6:0] body = mag[6:0];                 // everything after the sign bit

    reg  [2:0]        m;        // regime run length, 1..7
    reg signed [4:0]  k;
    reg  [11:0]       rest;
    integer i;
    always @* begin
        // Run length of bits equal to body[6]. 7 means "no terminator found".
        m = 3'd7;
        for (i = 0; i <= 5; i = i + 1)
            if (body[i] != body[6]) m = 3'd6 - i[2:0];   // highest differing bit wins (last write)
        k = body[6] ? $signed({2'b0, m}) - 5'sd1 : -$signed({2'b0, m});
        // Drop the regime and its terminator; the next 5 bits are e1 e0 f2 f1 f0
        // (bits that fell off the end are zero, as the standard requires).
        rest  = {body, 5'b0} << (m + 1);
        scale = (k <<< 2) + $signed({5'b0, rest[11:10]});
        sig   = {1'b1, rest[9:7]};
    end
endmodule
