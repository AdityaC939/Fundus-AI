// 32-bit accumulator for int8 products (one add per clock).
//
// 32 bits is enough for 2^17 products of magnitude 2^14 without overflow,
// far more than any dot product in the test data.
module acc_int8 (
    input  wire        clk,
    input  wire        clear,
    input  wire        add,
    input  wire [23:0] word,      // product word from mul_int8: bits [15:0]
    output wire        busy,
    output reg  [31:0] acc,
    output wire        err        // never set for int8, kept for a uniform interface
);
    always @(posedge clk) begin
        if (clear)
            acc <= 32'd0;
        else if (add)
            acc <= acc + {{16{word[15]}}, word[15:0]};
    end
    assign busy = 1'b0;
    assign err  = 1'b0;
endmodule
