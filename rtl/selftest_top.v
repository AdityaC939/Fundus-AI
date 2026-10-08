// Self-checking top level for the Tang Nano 1K. No external wiring needed.
//
// What it does after power-up:
//   1. LED check:   red, green, blue for ~0.6 s each, so you can confirm
//                   the colours (and pin mapping) before trusting the result.
//   2. Sweep test:  all 65,536 (a, b) input pairs go through the multiplier;
//                   every product word is folded into a CRC-32, which is compared
//                   with the CRC Python computed from the golden model.
//   3. Layer test:  real FundusAI dot products (weights x activations, already
//                   quantized by Python) are replayed from block RAM through
//                   multiplier + accumulator; each final accumulator value is
//                   compared with the exact value Python computed.
//   4. Result:      steady GREEN = both tests passed.
//                   blinking RED  = failure; number of blinks per group:
//                       1 = sweep CRC mismatch, 2 = layer mismatch, 3 = both.
//                   steady BLUE   = still running / stuck (should never stay on).
//
// Per-build settings come from selftest_params.vh, written by
// python/scripts/gen_selftest.py:
//   GOLDEN_CRC, ROM_DEPTH, ROM_AW, ACC_W, ACC_OFFSET and `LAYER_HEX
module selftest_top (
    input  wire clk,          // 27 MHz on-board oscillator
    output wire led_r,        // RGB LED, active low
    output wire led_g,
    output wire led_b
);
`include "selftest_params.vh"
`ifdef SIM_FAST
    localparam TW = 4;        // short LED phases for simulation
`else
    localparam TW = 24;       // 2^24 clocks at 27 MHz = 0.62 s
`endif
    localparam NW = ACC_W / 16;   // 16-bit ROM words per expected accumulator value

    // ------------------------------------------------------------------ ROM
    // Layout, repeated per dot product:  K | K words {a, b} | NW words expected (LSW first)
    // A K of 0 ends the list.
    reg [15:0] rom [0:ROM_DEPTH-1];
    initial $readmemh(`LAYER_HEX, rom);
    reg [ROM_AW-1:0] addr = 0;
    reg [15:0]       rom_q;
    always @(posedge clk) rom_q <= rom[addr];

    // ------------------------------------------------------------- datapath
    localparam S_IDENT = 4'd0, S_SWEEP = 4'd1, S_SWEEP_END = 4'd2,
               S_HDR_REQ = 4'd3, S_HDR = 4'd4, S_PAIR_REQ = 4'd5, S_PAIR = 4'd6,
               S_MUL = 4'd7, S_WAIT = 4'd8, S_EXP_REQ = 4'd9, S_EXP = 4'd10,
               S_DONE = 4'd11, S_SWEEP_BITS = 4'd12;
    reg [3:0] state = S_IDENT;

    reg [TW+1:0] timer = 0;
    reg [16:0]   cnt = 0;           // sweep counter / K counter
    reg [31:0]   crc = 32'hFFFFFFFF;
    reg [23:0]   crc_sr = 0;        // product word being shifted into the CRC
    reg [4:0]    crc_bit = 0;
    reg [7:0]    pa = 0, pb = 0;    // current layer pair
    reg [3:0]    j = 0;             // expected-word index
    reg          rec_bad = 0;
    reg          sweep_ok = 0;
    reg [7:0]    layer_bad = 0;     // number of mismatching dot products (saturating)
    reg [7:0]    layer_cnt = 0;     // number of dot products checked

    wire        sweeping = (state == S_SWEEP);
    wire [7:0]  ma = sweeping ? cnt[15:8] : pa;
    wire [7:0]  mb = sweeping ? cnt[7:0]  : pb;
    wire [23:0] word;
    mul_fmt mul (.a(ma), .b(mb), .word(word));

    // The CRC takes one bit per clock (24 clocks per product word). A one-word-
    // per-clock CRC needs ~380 LUTs; this needs a handful. The sweep then takes
    // 65,536 x 25 clocks = 61 ms, which nobody will notice.
    wire [31:0] crc_next;
    crc32_update #(.W(1)) crcu (.crc_in(crc), .data(crc_sr[23]), .crc_out(crc_next));

    wire             acc_clear = (state == S_HDR);
    wire             acc_add   = (state == S_MUL);
    wire             acc_busy, acc_err;
    wire [ACC_W-1:0] acc;
`ifdef FMT_INT8
    acc_int8 accu (.clk(clk), .clear(acc_clear), .add(acc_add), .word(word),
                   .busy(acc_busy), .acc(acc), .err(acc_err));
`else
    acc_serial #(.W(ACC_W), .OFFSET(ACC_OFFSET)) accu (
                   .clk(clk), .clear(acc_clear), .add(acc_add), .word(word),
                   .busy(acc_busy), .acc(acc), .err(acc_err));
`endif
    wire [15:0] acc_word = acc[j*16 +: 16];

    // --------------------------------------------------------------- control
    always @(posedge clk) begin
        timer <= timer + 1'b1;
        case (state)
            S_IDENT: if (&timer[TW+1:TW]) begin       // after 3 LED phases
                state <= S_SWEEP;
                cnt   <= 0;
            end
            S_SWEEP: begin                            // latch this pair's product
                crc_sr  <= word;
                crc_bit <= 0;
                state   <= S_SWEEP_BITS;
            end
            S_SWEEP_BITS: begin                       // fold it in, MSB first
                crc     <= crc_next;
                crc_sr  <= crc_sr << 1;
                crc_bit <= crc_bit + 1'b1;
                if (crc_bit == 5'd23) begin
                    cnt   <= cnt + 1'b1;
                    state <= (cnt[15:0] == 16'hFFFF) ? S_SWEEP_END : S_SWEEP;
                end
            end
            S_SWEEP_END: begin
                sweep_ok <= (crc == GOLDEN_CRC);
                addr     <= 0;
                state    <= S_HDR_REQ;
            end
            S_HDR_REQ: state <= S_HDR;
            S_HDR: begin
                if (rom_q == 16'd0) state <= S_DONE;
                else begin
                    cnt     <= rom_q;
                    rec_bad <= 1'b0;
                    addr    <= addr + 1'b1;
                    state   <= S_PAIR_REQ;
                end
            end
            S_PAIR_REQ: state <= S_PAIR;
            S_PAIR: begin
                pa    <= rom_q[15:8];
                pb    <= rom_q[7:0];
                addr  <= addr + 1'b1;
                state <= S_MUL;
            end
            S_MUL: state <= S_WAIT;                   // acc_add pulses in this state
            S_WAIT: if (!acc_busy) begin
                cnt <= cnt - 1'b1;
                if (cnt == 1) begin
                    j     <= 0;
                    state <= S_EXP_REQ;
                end else
                    state <= S_PAIR_REQ;
            end
            S_EXP_REQ: state <= S_EXP;
            S_EXP: begin
                addr <= addr + 1'b1;
                j    <= j + 1'b1;
                if (j == NW - 1) begin
                    if (rec_bad || acc_err || rom_q != acc_word)
                        layer_bad <= layer_bad + (layer_bad != 8'hFF);
                    layer_cnt <= layer_cnt + 1'b1;
                    state     <= S_HDR_REQ;
                end else begin
                    if (rom_q != acc_word) rec_bad <= 1'b1;
                    state <= S_EXP_REQ;
                end
            end
            default: ;                                // S_DONE: stay
        endcase
    end

    // -------------------------------------------------------------------- LED
    wire done  = (state == S_DONE);
    // A run that checked no dot products at all is not a pass.
    wire pass  = sweep_ok && (layer_bad == 0) && (layer_cnt != 0);
    wire [1:0] code = {(layer_bad != 0) || (layer_cnt == 0), !sweep_ok};

    // blink pattern: `code` short red flashes, then a pause (8 slots per group)
    wire [2:0] slot = timer[TW+1:TW-1];
    wire blink_on = !slot[0] && (slot[2:1] < code);

    wire r_on = (state == S_IDENT && timer[TW+1:TW] == 2'd0) || (done && !pass && blink_on);
    wire g_on = (state == S_IDENT && timer[TW+1:TW] == 2'd1) || (done && pass);
    wire b_on = (state == S_IDENT && timer[TW+1:TW] == 2'd2) || (!done && state != S_IDENT);

    assign led_r = ~r_on;
    assign led_g = ~g_on;
    assign led_b = ~b_on;
endmodule
