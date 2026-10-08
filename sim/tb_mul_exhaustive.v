// Exhaustive multiplier check in simulation.
//
// Feeds all 65,536 input pairs to the multiplier and compares every output word
// with golden_words.hex (written by Python), reporting the first mismatches.
// It also runs the same CRC as the FPGA and compares it with GOLDEN_CRC, so a
// pass here means the hardware check is computing the right thing too.
`timescale 1ns/1ps
module tb_mul_exhaustive;
`include "selftest_params.vh"

    reg  [23:0] golden [0:65535];
    reg  [7:0]  a, b;
    wire [23:0] word;
    reg  [31:0] crc;
    wire [31:0] crc_next;
    integer i, errors;

    mul_fmt dut (.a(a), .b(b), .word(word));
    crc32_update #(.W(24)) crcu (.crc_in(crc), .data(word), .crc_out(crc_next));

    initial begin
        $readmemh("golden_words.hex", golden);
        errors = 0;
        crc = 32'hFFFFFFFF;
        for (i = 0; i < 65536; i = i + 1) begin
            a = i[15:8];
            b = i[7:0];
            #1;
            if (word !== golden[i]) begin
                errors = errors + 1;
                if (errors <= 10)
                    $display("MISMATCH a=%02h b=%02h  rtl=%06h  golden=%06h", a, b, word, golden[i]);
            end
            crc = crc_next;
        end
        $display("products checked: 65536, mismatches: %0d", errors);
        $display("CRC rtl=%08h golden=%08h", crc, GOLDEN_CRC);
        if (errors == 0 && crc == GOLDEN_CRC) $display("PASS");
        else                                  $display("FAIL");
        $finish;
    end
endmodule
