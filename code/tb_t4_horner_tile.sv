`timescale 1ns/1ps
// tb_t4_horner_tile.sv
//
// Self-checking cycle-accurate SystemVerilog testbench for t4_horner_tile
// (t4_horner_tile.sv) and bf16_round_exact (bf16_round_exact.sv).
// Parameterizable over ACC_WIDTH (tested at 64, 128, and 576).

module tb_t4_horner_tile #(
    parameter integer ACC_WIDTH = 128
);
    reg                          clk;
    reg                          rst;

    reg                          in_valid;
    wire                         in_ready;
    reg  signed [ACC_WIDTH-1:0]  slot_val_0;
    reg  signed [ACC_WIDTH-1:0]  slot_val_1;
    reg  signed [ACC_WIDTH-1:0]  slot_val_2;
    reg  signed [ACC_WIDTH-1:0]  slot_val_3;
    reg                          slot_neg_0;
    reg                          slot_neg_1;
    reg                          slot_neg_2;
    reg                          slot_neg_3;
    reg  [3:0]                   valid_mask;
    reg                          plane_last;
    reg  [8:0]                   plane_shift;
    reg                          row_last;

    wire                         res_valid;
    reg                          res_ready;
    wire signed [ACC_WIDTH-1:0]  res_unscaled;

    t4_horner_tile #(
        .ACC_WIDTH(ACC_WIDTH)
    ) dut (
        .clk(clk),
        .rst(rst),
        .in_valid(in_valid),
        .in_ready(in_ready),
        .slot_val_0(slot_val_0),
        .slot_val_1(slot_val_1),
        .slot_val_2(slot_val_2),
        .slot_val_3(slot_val_3),
        .slot_neg_0(slot_neg_0),
        .slot_neg_1(slot_neg_1),
        .slot_neg_2(slot_neg_2),
        .slot_neg_3(slot_neg_3),
        .valid_mask(valid_mask),
        .plane_last(plane_last),
        .plane_shift(plane_shift),
        .row_last(row_last),
        .res_valid(res_valid),
        .res_ready(res_ready),
        .res_unscaled(res_unscaled)
    );

    // Connect tile output to combinational 576-bit 2^-266 -> BF16 RNE rounder
    reg  [9:0]          tb_scale_shift;
    reg  signed [575:0] ext_unscaled_576;
    reg  signed [575:0] scaled_num_576;
    always @(*) begin
        ext_unscaled_576 = $signed(res_unscaled);
        scaled_num_576   = ext_unscaled_576 <<< tb_scale_shift;
    end
    wire [15:0] tile_bf16_out;
    bf16_round_exact #(.W(576)) u_rounder (
        .numerator(scaled_num_576),
        .rounded(tile_bf16_out)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    integer pass_count;
    integer fail_count;
    integer active_clocks;
    reg     counting_clocks;

    always @(posedge clk) begin
        if (rst) begin
            active_clocks <= 0;
        end else if (counting_clocks) begin
            active_clocks <= active_clocks + 1;
        end
    end

    task check_cond(input cond, input [8*80-1:0] label);
        begin
            if (cond) begin
                pass_count = pass_count + 1;
            end else begin
                fail_count = fail_count + 1;
                $display("FAIL [t4_horner_tile ACC_WIDTH=%0d]: %0s", ACC_WIDTH, label);
            end
        end
    endtask

    function automatic signed [ACC_WIDTH-1:0] from_i64(input signed [63:0] v);
        reg signed [575:0] wide_v;
        begin
            wide_v   = {{512{v[63]}}, v};
            from_i64 = wide_v[ACC_WIDTH-1:0];
        end
    endfunction

    task send_beat(
        input signed [ACC_WIDTH-1:0] v0,
        input signed [ACC_WIDTH-1:0] v1,
        input signed [ACC_WIDTH-1:0] v2,
        input signed [ACC_WIDTH-1:0] v3,
        input [3:0]                  neg_m,
        input [3:0]                  val_m,
        input                        p_last,
        input [8:0]                  p_sh,
        input                        r_last
    );
        begin
            @(negedge clk);
            in_valid    = 1'b1;
            slot_val_0  = v0;
            slot_val_1  = v1;
            slot_val_2  = v2;
            slot_val_3  = v3;
            slot_neg_0  = neg_m[0];
            slot_neg_1  = neg_m[1];
            slot_neg_2  = neg_m[2];
            slot_neg_3  = neg_m[3];
            valid_mask  = val_m;
            plane_last  = p_last;
            plane_shift = p_sh;
            row_last    = r_last;
            @(posedge clk);
            while (!in_ready) begin
                @(posedge clk);
            end
            #1;
            in_valid = 1'b0;
        end
    endtask

    reg signed [ACC_WIDTH-1:0] exp_acc;
    reg signed [ACC_WIDTH-1:0] psum_ref;
    reg signed [ACC_WIDTH-1:0] wide_unit;
    reg signed [ACC_WIDTH-1:0] cap_rows [0:3];
    integer cap_idx;
    integer r_idx;

    initial begin
        pass_count      = 0;
        fail_count      = 0;
        counting_clocks = 1'b0;
        rst             = 1'b1;
        in_valid        = 1'b0;
        slot_val_0      = {ACC_WIDTH{1'b0}};
        slot_val_1      = {ACC_WIDTH{1'b0}};
        slot_val_2      = {ACC_WIDTH{1'b0}};
        slot_val_3      = {ACC_WIDTH{1'b0}};
        slot_neg_0      = 1'b0;
        slot_neg_1      = 1'b0;
        slot_neg_2      = 1'b0;
        slot_neg_3      = 1'b0;
        valid_mask      = 4'b0000;
        plane_last      = 1'b0;
        plane_shift     = 9'd0;
        row_last        = 1'b0;
        res_ready       = 1'b1;
        tb_scale_shift  = 10'd266;

        repeat (3) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // ------------------------------------------------------------------
        // TEST 1: Empty row (valid_mask = 0, plane_last = 1, row_last = 1)
        //   Completes in 1 beat -> res_unscaled == 0, BF16 == +0.0 (0x0000)
        // ------------------------------------------------------------------
        @(posedge clk);
        #1;
        active_clocks   = 0;
        counting_clocks = 1'b1;
        send_beat(from_i64(64'sd99), from_i64(64'sd88), from_i64(64'sd77), from_i64(64'sd66),
                  4'b1111, 4'b0000, 1'b1, 9'd0, 1'b1);
        counting_clocks = 1'b0;
        check_cond(res_valid === 1'b1, "T1 empty row asserts res_valid in 1 clock");
        check_cond(res_unscaled === {ACC_WIDTH{1'b0}}, "T1 empty row res_unscaled == 0");
        check_cond(tile_bf16_out === 16'h0000, "T1 empty row BF16 == +0.0");
        check_cond(active_clocks == 1, "T1 empty row exact 1 beat clock");
        @(posedge clk); // Drain output handshake
        #1;
        check_cond(res_valid === 1'b0, "T1 res_valid clears after handshake");

        // ------------------------------------------------------------------
        // TEST 2: Single-plane 4-slot signed mix with terminal plane_shift = 3
        //   (+35 - 12 + (-7) - (-20)) << 3 = (35 - 12 - 7 + 20) << 3 = 36 << 3 = 288
        //   288.0 in BF16 = 0x4390
        // ------------------------------------------------------------------
        active_clocks   = 0;
        counting_clocks = 1'b1;
        send_beat(from_i64(64'sd35), from_i64(64'sd12), from_i64(-64'sd7), from_i64(-64'sd20),
                  4'b1010, 4'b1111, 1'b1, 9'd3, 1'b1);
        counting_clocks = 1'b0;
        check_cond(res_valid === 1'b1, "T2 4-slot single plane asserts res_valid");
        check_cond(res_unscaled === from_i64(64'sd288), "T2 4-slot signed tree + shift == 288");
        check_cond(tile_bf16_out === 16'h4390, "T2 BF16 == 288.0 (0x4390)");
        check_cond(active_clocks == 1, "T2 exact 1 beat clock");
        @(posedge clk);
        #1;

        // ------------------------------------------------------------------
        // TEST 3: Multi-plane, multi-beat zero-stall Horner chain (0 stall clocks!)
        //   Plane 0 (7 slots -> 2 beats, shift_to_next = 4):
        //     Beat 0 (mask 1111): +100 - 30 + 25 + 15 = 110
        //     Beat 1 (mask 0111): +40 - 10 + 5        = 35  -> p0 = 145, acc = 145 << 4 = 2320
        //   Plane 1 (1 slot  -> 1 beat, shift_to_next = 5):
        //     Beat 2 (mask 0001): -120                      -> (2320 - 120) << 5 = 2200 << 5 = 70400
        //   Plane 2 (5 slots -> 2 beats, shift_to_next = 1):
        //     Beat 3 (mask 1111): +500 + 300 - 200 + 50 = 650
        //     Beat 4 (mask 0001): -50                   = -50 -> p2 = 600, (70400 + 600) << 1 = 142000
        //   Must complete in EXACTLY 5 clocks (zero inter-plane stall clocks!).
        // ------------------------------------------------------------------
        active_clocks   = 0;
        counting_clocks = 1'b1;
        send_beat(from_i64(64'sd100), from_i64(64'sd30),  from_i64(64'sd25),  from_i64(64'sd15),
                  4'b0010, 4'b1111, 1'b0, 9'd0, 1'b0);
        send_beat(from_i64(64'sd40),  from_i64(64'sd10),  from_i64(64'sd5),   from_i64(64'sd999),
                  4'b0010, 4'b0111, 1'b1, 9'd4, 1'b0);
        send_beat(from_i64(64'sd120), from_i64(64'sd0),   from_i64(64'sd0),   from_i64(64'sd0),
                  4'b0001, 4'b0001, 1'b1, 9'd5, 1'b0);
        send_beat(from_i64(64'sd500), from_i64(64'sd300), from_i64(64'sd200), from_i64(64'sd50),
                  4'b0100, 4'b1111, 1'b0, 9'd0, 1'b0);
        send_beat(from_i64(64'sd50),  from_i64(64'sd999), from_i64(64'sd999), from_i64(64'sd999),
                  4'b0001, 4'b0001, 1'b1, 9'd1, 1'b1);
        counting_clocks = 1'b0;
        check_cond(res_valid === 1'b1, "T3 multi-plane chain asserts res_valid");
        check_cond(res_unscaled === from_i64(64'sd142000), "T3 multi-plane Horner exact == 142000");
        check_cond(active_clocks == 5, "T3 exact 5 clocks across 3 planes (0 stall clocks between planes)");
        @(posedge clk);
        #1;

        // ------------------------------------------------------------------
        // TEST 4: Wide arbitrary barrel-shifter test scaled to ACC_WIDTH
        //   Verifies large plane_shift (36 at 64b, 92 at 128b, 300 at 576b)
        //   plus high-order cancellation back to exact +3.5 (0x4060).
        // ------------------------------------------------------------------
        wide_unit = {{(ACC_WIDTH-1){1'b0}}, 1'b1};
        if (ACC_WIDTH == 64) begin
            // ((+5 - 5) << 36) + (7 << 0) = 7; at tb_scale_shift=265 -> 7 * 2^-1 = 3.5 (0x4060)
            tb_scale_shift = 10'd265;
            send_beat(from_i64(64'sd5), from_i64(64'sd5), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0010, 4'b0011, 1'b1, 9'd36, 1'b0);
            send_beat(from_i64(64'sd7), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0000, 4'b0001, 1'b1, 9'd0, 1'b1);
            check_cond(res_unscaled === from_i64(64'sd7) && tile_bf16_out === 16'h4060,
                       "T4 64-bit shift=36 cancellation -> 3.5 (0x4060)");
            @(posedge clk); #1;

            // Non-zero wide shift: (3 << 40) - (1 << 40) + 9 = (2 << 40) + 9
            exp_acc = (wide_unit <<< 41) + from_i64(64'sd9);
            send_beat(from_i64(64'sd3), from_i64(64'sd1), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0010, 4'b0011, 1'b1, 9'd40, 1'b0);
            send_beat(from_i64(64'sd9), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0000, 4'b0001, 1'b1, 9'd0, 1'b1);
            check_cond(res_unscaled === exp_acc, "T4B 64-bit non-zero shift=40 exact");
            @(posedge clk); #1;
        end else if (ACC_WIDTH == 128) begin
            tb_scale_shift = 10'd265;
            exp_acc = (wide_unit <<< 93) - (wide_unit <<< 93) + from_i64(64'sd7);
            send_beat(from_i64(64'sd2), from_i64(64'sd2), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0010, 4'b0011, 1'b1, 9'd92, 1'b0);
            send_beat(from_i64(64'sd7), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0000, 4'b0001, 1'b1, 9'd0, 1'b1);
            check_cond(res_unscaled === exp_acc && tile_bf16_out === 16'h4060,
                       "T4 128-bit shift=92 cancellation -> 3.5 (0x4060)");
            @(posedge clk); #1;

            exp_acc = (wide_unit <<< 95) + from_i64(64'sd13);
            send_beat(from_i64(64'sd1), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0000, 4'b0001, 1'b1, 9'd95, 1'b0);
            send_beat(from_i64(64'sd13), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0000, 4'b0001, 1'b1, 9'd0, 1'b1);
            check_cond(res_unscaled === exp_acc, "T4B 128-bit non-zero shift=95 exact");
            @(posedge clk); #1;
        end else begin
            tb_scale_shift = 10'd265;
            send_beat((wide_unit <<< 200), (wide_unit <<< 200), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0010, 4'b0011, 1'b1, 9'd300, 1'b0);
            send_beat(from_i64(64'sd7), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0000, 4'b0001, 1'b1, 9'd0, 1'b1);
            check_cond(res_unscaled === from_i64(64'sd7) && tile_bf16_out === 16'h4060,
                       "T4 576-bit shift=300 cancellation -> 3.5 (0x4060)");
            @(posedge clk); #1;

            exp_acc = (wide_unit <<< 310) - from_i64(64'sd19);
            send_beat(from_i64(64'sd1), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0000, 4'b0001, 1'b1, 9'd310, 1'b0);
            send_beat(from_i64(64'sd19), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0001, 4'b0001, 1'b1, 9'd0, 1'b1);
            check_cond(res_unscaled === exp_acc, "T4B 576-bit non-zero shift=310 exact");
            @(posedge clk); #1;
        end
        tb_scale_shift = 10'd266;

        // ------------------------------------------------------------------
        // TEST 5: Zero-bubble back-to-back 4-row streaming (0 idle cycles between rows!)
        //   Row 0 (1 beat):  +11 + 22 = 33 << 1 = 66
        //   Row 1 (2 beats): (+10 << 2) + 5 = 45
        //   Row 2 (1 beat):  -17 << 0 = -17
        //   Row 3 (2 beats): (8 + 4 = 12) + (-3) = 9 << 3 = 72
        //   Total input beats = 1 + 2 + 1 + 2 = 6 beats in 6 consecutive clocks!
        // ------------------------------------------------------------------
        cap_idx = 0;
        @(negedge clk);
        active_clocks   = 0;
        counting_clocks = 1'b1;

        // Beat 0: Row 0 (1-beat row)
        in_valid = 1'b1;
        slot_val_0 = from_i64(64'sd11); slot_val_1 = from_i64(64'sd22);
        slot_val_2 = {ACC_WIDTH{1'b0}}; slot_val_3 = {ACC_WIDTH{1'b0}};
        slot_neg_0 = 1'b0; slot_neg_1 = 1'b0; slot_neg_2 = 1'b0; slot_neg_3 = 1'b0;
        valid_mask = 4'b0011; plane_last = 1'b1; plane_shift = 9'd1; row_last = 1'b1;
        @(posedge clk); #1;
        if (res_valid && res_ready) begin cap_rows[cap_idx] = res_unscaled; cap_idx = cap_idx + 1; end

        // Beat 1: Row 1 plane 0 (simultaneous with Row 0 res_valid handshake!)
        @(negedge clk);
        slot_val_0 = from_i64(64'sd10); valid_mask = 4'b0001;
        plane_last = 1'b1; plane_shift = 9'd2; row_last = 1'b0;
        @(posedge clk); #1;

        // Beat 2: Row 1 plane 1 (row_last)
        @(negedge clk);
        slot_val_0 = from_i64(64'sd5); valid_mask = 4'b0001;
        plane_last = 1'b1; plane_shift = 9'd0; row_last = 1'b1;
        @(posedge clk); #1;
        if (res_valid && res_ready) begin cap_rows[cap_idx] = res_unscaled; cap_idx = cap_idx + 1; end

        // Beat 3: Row 2 (1-beat row right after Row 1!)
        @(negedge clk);
        slot_val_0 = from_i64(64'sd17); slot_neg_0 = 1'b1; valid_mask = 4'b0001;
        plane_last = 1'b1; plane_shift = 9'd0; row_last = 1'b1;
        @(posedge clk); #1;
        if (res_valid && res_ready) begin cap_rows[cap_idx] = res_unscaled; cap_idx = cap_idx + 1; end

        // Beat 4: Row 3 beat 0 (plane_last = 0 right after Row 2!)
        @(negedge clk);
        slot_val_0 = from_i64(64'sd8); slot_val_1 = from_i64(64'sd4);
        slot_neg_0 = 1'b0; slot_neg_1 = 1'b0; valid_mask = 4'b0011;
        plane_last = 1'b0; plane_shift = 9'd0; row_last = 1'b0;
        @(posedge clk); #1;

        // Beat 5: Row 3 beat 1 (plane_last = 1, row_last = 1)
        @(negedge clk);
        slot_val_0 = from_i64(64'sd3); slot_neg_0 = 1'b1; valid_mask = 4'b0001;
        plane_last = 1'b1; plane_shift = 9'd3; row_last = 1'b1;
        @(posedge clk); #1;
        if (res_valid && res_ready) begin cap_rows[cap_idx] = res_unscaled; cap_idx = cap_idx + 1; end

        @(negedge clk);
        in_valid = 1'b0;
        counting_clocks = 1'b0;
        @(posedge clk); #1;

        check_cond(cap_idx == 4, "T5 captured all 4 back-to-back rows without bubbles");
        check_cond(active_clocks == 6, "T5 exact 6 streaming clocks for 6 beats across 4 rows");
        check_cond(cap_rows[0] === from_i64(64'sd66),  "T5 Row 0 == 66");
        check_cond(cap_rows[1] === from_i64(64'sd45),  "T5 Row 1 == 45");
        check_cond(cap_rows[2] === from_i64(-64'sd17), "T5 Row 2 == -17");
        check_cond(cap_rows[3] === from_i64(64'sd72),  "T5 Row 3 == 72");

        // ------------------------------------------------------------------
        // TEST 6: Backpressure (`res_ready = 0` multi-cycle stall) & upstream
        //         bubble (`in_valid = 0`) torture test across 8 rows
        // ------------------------------------------------------------------
        for (r_idx = 0; r_idx < 8; r_idx = r_idx + 1) begin
            res_ready = 1'b0; // Hold downstream stalled while row computes & finishes
            psum_ref = from_i64(64'sd13 * (r_idx + 1)) - from_i64(64'sd5 * r_idx);
            exp_acc  = ((psum_ref <<< 3) + from_i64(64'sd21 - 4 * r_idx)) <<< 2;

            // Beat 0 of plane 0
            send_beat(from_i64(64'sd13 * (r_idx + 1)), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0000, 4'b0001, 1'b0, 9'd0, 1'b0);
            // Insert upstream idle bubble mid-plane
            repeat (2) @(posedge clk);
            // Beat 1 of plane 0 (plane_last = 1, shift = 3)
            send_beat(from_i64(64'sd5 * r_idx), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0001, 4'b0001, 1'b1, 9'd3, 1'b0);
            // Beat 2: plane 1 (row_last = 1, shift = 2)
            send_beat(from_i64(64'sd21 - 4 * r_idx), {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}}, {ACC_WIDTH{1'b0}},
                      4'b0000, 4'b0001, 1'b1, 9'd2, 1'b1);

            // Output must be valid and held steady across 3 backpressure stall clocks while in_ready == 0!
            check_cond(res_valid === 1'b1 && in_ready === 1'b0,
                       "T6 backpressure holds res_valid=1 and deasserts in_ready=0");
            repeat (3) @(posedge clk);
            #1;
            check_cond(res_valid === 1'b1 && res_unscaled === exp_acc,
                       "T6 output preserved bit-exact across 3-cycle res_ready=0 stall");
            @(negedge clk);
            res_ready = 1'b1;
            @(posedge clk);
            #1;
            check_cond(res_valid === 1'b0, "T6 res_valid clears once res_ready=1");
        end

        $display("T4_RTL_SIM_RESULT ACC_WIDTH=%0d PASS=%0d FAIL=%0d", ACC_WIDTH, pass_count, fail_count);
        if (fail_count != 0) begin
            $fatal(1, "tb_t4_horner_tile failed with %0d errors", fail_count);
        end
        $finish;
    end
endmodule
