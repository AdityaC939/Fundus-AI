// Exact fixed-point accumulator (posit quire / Kulisch accumulator), bit-serial.
//
// Holds the running sum as a W-bit two's complement integer whose LSB is
// worth 2^-OFFSET. A product sig * 2^scale is added exactly: no rounding ever.
//
// Why bit-serial: a W = 128 bit quire with a parallel adder and a barrel
// shifter would need most of the 1,152 LUTs on the Tang Nano 1K. Instead the
// accumulator is a ring of flip-flops that rotates one bit per clock through a
// single full adder. One add takes W + 8 clocks (~5 us at 27 MHz) which is
// irrelevant for a self-test, and the logic is only a few dozen LUTs.
//
// 8 extra low "guard" bits are kept below the LSB because the 8-bit sig of
// the smallest products sits partly below 2^-OFFSET. Those bits must always
// end up zero; `err` reports it if they don't (it would mean a product was
// not on the accumulator grid, i.e. a bug).
//
// Specials: a NaN/NaR or inf product sets the sticky `err` flag (real layer
// data never contains them).
module acc_serial #(
    parameter W      = 128,
    parameter OFFSET = 48
) (
    input  wire         clk,
    input  wire         clear,
    input  wire         add,       // pulse while !busy to start adding `word`
    input  wire [23:0]  word,      // product word: [18:17] class, [16] sign, [15:8] scale, [7:0] sig
    output wire         busy,
    output wire [W-1:0] acc,
    output wire         err
);
    localparam N  = W + 8;                 // internal width incl. guard bits
    localparam CW = $clog2(N + 1);

    reg [N-1:0]  ring;
    reg [CW-1:0] bitcnt;
    reg [CW-1:0] delay;                    // clocks until the product's LSB lines up
    reg [7:0]    psh;                      // product bits still to add, LSB first
    reg          running, sub, carry, special;

    wire [1:0]        cls   = word[18:17];
    wire signed [7:0] scale = word[15:8];
    // bit index (in the internal ring) of the product's LSB; >= 1 for all formats
    wire signed [CW+1:0] pos = scale + OFFSET + 8;

    // one full-adder step on the ring's current low bit
    wire pbit = (delay == 0) ? psh[0] : 1'b0;
    wire bbit = pbit ^ sub;                // subtract = add the inverted bits + 1
    wire sum  = ring[0] ^ bbit ^ carry;
    wire cout = (ring[0] & bbit) | (ring[0] & carry) | (bbit & carry);

    always @(posedge clk) begin
        if (clear) begin
            ring    <= {N{1'b0}};
            running <= 1'b0;
            special <= 1'b0;
        end else if (running) begin
            ring  <= {sum, ring[N-1:1]};   // rotate right, new bit enters at the top
            carry <= cout;
            if (delay == 0) psh   <= psh >> 1;
            else            delay <= delay - 1'b1;
            bitcnt <= bitcnt + 1'b1;
            if (bitcnt == N - 1) running <= 1'b0;
        end else if (add) begin
            if (cls == 2'd0) begin
                running <= 1'b1;
                bitcnt  <= 0;
                delay   <= pos[CW-1:0];
                psh     <= word[7:0];
                sub     <= word[16];
                carry   <= word[16];
            end else if (cls != 2'd1) begin
                special <= 1'b1;           // NaN / NaR / inf
            end
        end
    end

    assign busy = running;
    assign acc  = ring[N-1:8];
    assign err  = special | (|ring[7:0]);
endmodule
