// Runs the complete FPGA design (selftest_top) in simulation and reads the LED.
//
// Compile with -DSIM_FAST so the LED phases are a few clocks long instead of
// 0.6 s. Expectation is passed in with -DEXPECT_PASS (green) or left out (red).
`timescale 1ns/1ps
module tb_selftest;
    reg clk = 0;
    always #18.5 clk = ~clk;           // ~27 MHz

    wire led_r, led_g, led_b;
    selftest_top dut (.clk(clk), .led_r(led_r), .led_g(led_g), .led_b(led_b));

    integer cycles = 0;
    always @(posedge clk) cycles = cycles + 1;

    initial begin
        if ($test$plusargs("vcd")) begin
            $dumpfile("tb_selftest.vcd");
            $dumpvars(0, tb_selftest);
        end
        wait (dut.state == dut.S_DONE);
        repeat (200) @(posedge clk);   // let the LED pattern run for a while
        $display("done after %0d clocks: sweep_ok=%0d  dot products checked=%0d  mismatching=%0d",
                 cycles, dut.sweep_ok, dut.layer_cnt, dut.layer_bad);
        $display("LED: %s", dut.pass ? "GREEN (pass)" : "RED (fail)");
`ifdef EXPECT_PASS
        if (dut.pass) $display("PASS"); else $display("FAIL");
`else
        if (!dut.pass) $display("PASS (failure detected as expected)"); else $display("FAIL (fault not detected)");
`endif
        $finish;
    end

    initial begin
        #(64'd400_000_000);            // 400 ms of simulated time is far more than needed
        $display("FAIL: timeout, state=%0d", dut.state);
        $finish;
    end
endmodule
