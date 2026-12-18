`timescale 1ns/1ps
// tb_resident_plan_tile.sv
//
// Self-checking cycle-accurate SystemVerilog testbench for ResidentBinStreamTile
// (resident_plan_tile.sv) and bf16_round_exact (bf16_round_exact.sv).
// Parameterizable over SRC_W and ACC_W (tested at 64/64, 64/128, and 576/576).

module tb_resident_plan_tile #(
    parameter integer SRC_W = 64,
    parameter integer ACC_W = 128
);
    localparam integer SCALE_W = 10;
    localparam integer ADDR_W  = 14;

    reg                      clk;
    reg                      rst;

    reg                      row_valid;
    wire                     row_ready;
    reg  [SCALE_W-1:0]       row_scale_shift;
    reg                      row_is_empty;

    reg                      uop_valid;
    wire                     uop_ready;
    reg  [ADDR_W-1:0]        uop_src_addr;
    reg                      uop_negate;
    reg                      uop_group_last;
    reg  [8:0]               uop_rel_shift;
    reg                      uop_bin_last;
    reg  [6:0]               uop_half_gap;
    reg                      uop_row_last;

    wire [ADDR_W-1:0]        src_rd_addr;
    reg  signed [SRC_W-1:0]  src_rd_data;

    wire                     res_valid;
    reg                      res_ready;
    wire signed [ACC_W-1:0]  res_unscaled;
    wire [SCALE_W-1:0]       res_scale_shift;

    // Prepared source + shared subset-DAG memory model (0..31)
    reg signed [SRC_W-1:0] sram_mem [0:31];
    always @(*) begin
        src_rd_data = sram_mem[src_rd_addr[4:0]];
    end

    ResidentBinStreamTile #(
        .SRC_W(SRC_W),
        .ACC_W(ACC_W),
        .SCALE_W(SCALE_W),
        .ADDR_W(ADDR_W)
    ) dut (
        .clk(clk),
        .rst(rst),
        .row_valid(row_valid),
        .row_ready(row_ready),
        .row_scale_shift(row_scale_shift),
        .row_is_empty(row_is_empty),
        .uop_valid(uop_valid),
        .uop_ready(uop_ready),
        .uop_src_addr(uop_src_addr),
        .uop_negate(uop_negate),
        .uop_group_last(uop_group_last),
        .uop_rel_shift(uop_rel_shift),
        .uop_bin_last(uop_bin_last),
        .uop_half_gap(uop_half_gap),
        .uop_row_last(uop_row_last),
        .src_rd_addr(src_rd_addr),
        .src_rd_data(src_rd_data),
        .res_valid(res_valid),
        .res_ready(res_ready),
        .res_unscaled(res_unscaled),
        .res_scale_shift(res_scale_shift)
    );

    // Connect tile output to combinational 576-bit 2^-266 -> BF16 RNE rounder
    reg signed [575:0] ext_unscaled_576;
    reg signed [575:0] scaled_num_576;
    always @(*) begin
        ext_unscaled_576 = $signed(res_unscaled);
        scaled_num_576   = ext_unscaled_576 <<< res_scale_shift;
    end
    wire [15:0] tile_bf16_out;
    bf16_round_exact #(.W(576)) u_tile_rounder (
        .numerator(scaled_num_576),
        .rounded(tile_bf16_out)
    );

    // Standalone 550-bit bf16_round_exact instance for direct IEEE-754 RNE corner checks
    reg  signed [549:0] direct_num_550;
    wire        [15:0]  direct_bf16_out;
    bf16_round_exact #(.W(550)) u_direct_rounder (
        .numerator(direct_num_550),
        .rounded(direct_bf16_out)
    );

    initial clk = 1'b0;
    always #5 clk = ~clk;

    // Cycle counters tracking exact internal FSM states per row
    integer cnt_idle;
    integer cnt_exec;
    integer cnt_gap;
    integer cnt_out;
    reg     counting_active;

    always @(posedge clk) begin
        if (rst || !counting_active) begin
            cnt_idle <= 0;
            cnt_exec <= 0;
            cnt_gap  <= 0;
            cnt_out  <= 0;
        end else begin
            case (dut.state)
                2'd0: cnt_idle <= cnt_idle + 1;
                2'd1: cnt_exec <= cnt_exec + 1;
                2'd2: cnt_gap  <= cnt_gap  + 1;
                2'd3: cnt_out  <= cnt_out  + 1;
            endcase
        end
    end

    integer pass_count;
    integer fail_count;
    integer i;

    task check_cond(input cond, input [8*80-1:0] label);
        begin
            if (cond) begin
                pass_count = pass_count + 1;
            end else begin
                fail_count = fail_count + 1;
                $display("FAIL [ACC_W=%0d]: %0s", ACC_W, label);
            end
        end
    endtask

    task send_uop(
        input [ADDR_W-1:0] addr,
        input              neg,
        input              grp_last,
        input [8:0]        rsh,
        input              bin_last,
        input [6:0]        hgap,
        input              r_last
    );
        begin
            @(negedge clk);
            while (!uop_ready) @(negedge clk);
            uop_valid      = 1'b1;
            uop_src_addr   = addr;
            uop_negate     = neg;
            uop_group_last = grp_last;
            uop_rel_shift  = rsh;
            uop_bin_last   = bin_last;
            uop_half_gap   = hgap;
            uop_row_last   = r_last;
            @(posedge clk);
            #1;
            uop_valid      = 1'b0;
        end
    endtask

    task check_direct_round(
        input signed [549:0] num,
        input        [15:0]  exp_bf16,
        input [8*80-1:0]     label
    );
        begin
            direct_num_550 = num;
            #1;
            if (direct_bf16_out === exp_bf16) begin
                pass_count = pass_count + 1;
            end else begin
                fail_count = fail_count + 1;
                $display("FAIL [bf16_round_exact]: %0s got=0x%04x exp=0x%04x", label, direct_bf16_out, exp_bf16);
            end
        end
    endtask

    reg signed [ACC_W-1:0] exp_val;
    reg signed [ACC_W-1:0] held_res;
    reg [15:0]             held_bf16;

    initial begin
        pass_count      = 0;
        fail_count      = 0;
        counting_active = 1'b0;
        rst             = 1'b1;
        row_valid       = 1'b0;
        row_scale_shift = {SCALE_W{1'b0}};
        row_is_empty    = 1'b0;
        uop_valid       = 1'b0;
        uop_src_addr    = {ADDR_W{1'b0}};
        uop_negate      = 1'b0;
        uop_group_last  = 1'b0;
        uop_rel_shift   = 9'd0;
        uop_bin_last    = 1'b0;
        uop_half_gap    = 7'd0;
        uop_row_last    = 1'b0;
        res_ready       = 1'b1;
        direct_num_550  = 550'sd0;

        for (i = 0; i < 32; i = i + 1) begin
            sram_mem[i] = {SRC_W{1'b0}};
        end
        // Populate source X[0..7] and shared subset-DAG T[8..15]
        sram_mem[0]  = $signed(64'sd10);
        sram_mem[1]  = $signed(64'sd25);
        sram_mem[2]  = $signed(-64'sd7);
        sram_mem[3]  = $signed(64'sd100);
        sram_mem[4]  = $signed(64'sd3);
        sram_mem[5]  = $signed(64'sd128);   // exact 2^7
        sram_mem[6]  = $signed(64'sd50000);
        sram_mem[7]  = $signed(64'sd49999);
        sram_mem[8]  = $signed(64'sd35);    // DAG node: X[0] + X[1]
        sram_mem[9]  = $signed(64'sd93);    // DAG node: X[3] + X[2]
        sram_mem[10] = $signed(64'sd1);

        repeat (3) @(posedge clk);
        @(negedge clk);
        rst = 1'b0;

        // ------------------------------------------------------------------
        // TEST 1: Empty row fast-exit (0 ST_EXEC clocks, 0 ST_GAP_SHIFT clocks)
        // ------------------------------------------------------------------
        counting_active = 1'b1;
        row_valid       = 1'b1;
        row_is_empty    = 1'b1;
        row_scale_shift = 10'd266;
        @(posedge clk); // ST_IDLE consumes empty row header -> ST_OUT
        @(negedge clk);
        row_valid    = 1'b0;
        row_is_empty = 1'b0;
        check_cond(res_valid === 1'b1, "T1 empty row asserts res_valid");
        check_cond(res_unscaled === {ACC_W{1'b0}}, "T1 empty row res_unscaled == 0");
        check_cond(tile_bf16_out === 16'h0000, "T1 empty row BF16 == +0.0");
        @(posedge clk); // ST_OUT handshake completes
        #1;
        check_cond(cnt_idle == 1 && cnt_exec == 0 && cnt_gap == 0 && cnt_out == 1,
                   "T1 empty row exact 2 clocks (1 IDLE, 0 EXEC, 0 GAP, 1 OUT)");
        @(negedge clk);
        counting_active = 1'b0;
        @(posedge clk);

        // ------------------------------------------------------------------
        // TEST 2: Unit odd bin q_0 = 1 (d_0 = 0), 2-member pre-shift group at shift 3
        //   Result = 1 * ((10 + 25) << 3) = 280. At scale_shift = 266 -> 280.0 = 0x438c
        // ------------------------------------------------------------------
        @(negedge clk);
        counting_active = 1'b1;
        row_valid       = 1'b1;
        row_is_empty    = 1'b0;
        row_scale_shift = 10'd266;
        @(posedge clk);
        @(negedge clk);
        row_valid = 1'b0;
        uop_valid      = 1'b1;
        uop_src_addr   = 14'd0;
        uop_negate     = 1'b0;
        uop_group_last = 1'b0;
        uop_rel_shift  = 9'd3;
        uop_bin_last   = 1'b0;
        uop_half_gap   = 7'd0;
        uop_row_last   = 1'b0;
        @(posedge clk); // EXEC cycle 1
        @(negedge clk);
        uop_src_addr   = 14'd1;
        uop_group_last = 1'b1;
        uop_bin_last   = 1'b1;
        uop_half_gap   = 7'd0;
        uop_row_last   = 1'b1;
        @(posedge clk); // EXEC cycle 2 -> ST_OUT
        @(negedge clk);
        uop_valid = 1'b0;
        check_cond(res_valid === 1'b1, "T2 unit bin res_valid");
        check_cond(res_unscaled === $signed(64'sd280), "T2 unit bin res_unscaled == 280");
        check_cond(tile_bf16_out === 16'h438c, "T2 unit bin BF16 == 280.0 (0x438c)");
        @(posedge clk); // ST_OUT
        #1;
        check_cond(cnt_idle == 1 && cnt_exec == 2 && cnt_gap == 0 && cnt_out == 1,
                   "T2 unit bin exact 4 clocks (0 GAP)");
        @(negedge clk);
        counting_active = 1'b0;
        @(posedge clk);

        // ------------------------------------------------------------------
        // TEST 3: Zero-Stall Adjacent Odd Bins q = 9 -> 7 -> 5 -> 3 -> 1
        //   All inter-bin gaps have d_t = 1 (and final d_0 = 0): MUST incur 0 GAP clocks!
        //   q=9: DAG[8]=35 << 1 = 70        -> 9 * 70  = 630
        //   q=7: (X[3]=100 - X[0]=10) << 0  -> 7 * 90  = 630
        //   q=5: DAG[9]=93 << 2 = 372       -> 5 * 372 = 1860
        //   q=3: (-X[2]=+7) << 0 = 7        -> 3 * 7   = 21
        //   q=1: X[4]=3 << 1 = 6            -> 1 * 6   = 6
        //   Total = 630 + 630 + 1860 + 21 + 6 = 3147
        // ------------------------------------------------------------------
        @(negedge clk);
        counting_active = 1'b1;
        row_valid       = 1'b1;
        row_is_empty    = 1'b0;
        row_scale_shift = 10'd266;
        @(posedge clk);
        #1;
        row_valid = 1'b0;

        send_uop(14'd8, 1'b0, 1'b1, 9'd1, 1'b1, 7'd1, 1'b0); // q=9 -> q=7 (d=1)
        send_uop(14'd3, 1'b0, 1'b0, 9'd0, 1'b0, 7'd0, 1'b0); // q=7 member 1
        send_uop(14'd0, 1'b1, 1'b1, 9'd0, 1'b1, 7'd1, 1'b0); // q=7 -> q=5 (d=1)
        send_uop(14'd9, 1'b0, 1'b1, 9'd2, 1'b1, 7'd1, 1'b0); // q=5 -> q=3 (d=1)
        send_uop(14'd2, 1'b1, 1'b1, 9'd0, 1'b1, 7'd1, 1'b0); // q=3 -> q=1 (d=1)
        send_uop(14'd4, 1'b0, 1'b1, 9'd1, 1'b1, 7'd0, 1'b1); // q=1 end   (d=0)

        #1;
        check_cond(res_valid === 1'b1, "T3 adjacent chain res_valid");
        check_cond(res_unscaled === $signed(64'sd3147), "T3 adjacent chain res_unscaled == 3147");
        @(posedge clk); // ST_OUT
        #1;
        check_cond(cnt_gap == 0, "T3 ZERO stall clocks across 4 consecutive d_t == 1 adjacent odd bins");
        check_cond(cnt_idle == 1 && cnt_exec == 6 && cnt_out == 1,
                   "T3 exact 8 clocks (1 IDLE + 6 EXEC + 0 GAP + 1 OUT)");
        @(negedge clk);
        counting_active = 1'b0;
        @(posedge clk);

        // ------------------------------------------------------------------
        // TEST 4: Zero-Stall Terminal Adjacent Bin q_0 = 3 (d_0 = 1 on uop_row_last)
        //   3 * (128 << 0) = 384.0 (0x43c0), 0 ST_GAP_SHIFT clocks!
        // ------------------------------------------------------------------
        @(negedge clk);
        counting_active = 1'b1;
        row_valid       = 1'b1;
        row_is_empty    = 1'b0;
        row_scale_shift = 10'd266;
        @(posedge clk);
        #1;
        row_valid = 1'b0;
        send_uop(14'd5, 1'b0, 1'b1, 9'd0, 1'b1, 7'd1, 1'b1); // q_0=3, d_0=1, row_last=1
        #1;
        check_cond(res_valid === 1'b1, "T4 terminal d_0=1 res_valid");
        check_cond(res_unscaled === $signed(64'sd384), "T4 terminal d_0=1 res_unscaled == 384");
        check_cond(tile_bf16_out === 16'h43c0, "T4 terminal d_0=1 BF16 == 384.0 (0x43c0)");
        @(posedge clk);
        #1;
        check_cond(cnt_idle == 1 && cnt_exec == 1 && cnt_gap == 0 && cnt_out == 1,
                   "T4 terminal d_0=1 exact 3 clocks (0 GAP)");
        @(negedge clk);
        counting_active = 1'b0;
        @(posedge clk);

        // ------------------------------------------------------------------
        // TEST 5A: Sparse & Odd Multi-Bit Gaps q_1 = 135 -> q_0 = 7
        //   d_1 = (135 - 7)/2 = 64 -> popcount(64 >> 1) = 1 gap clock
        //   d_0 = (7 - 1)/2   = 3  -> bit 0 in ST_EXEC + popcount(3 >> 1) = 1 gap clock
        //   Result = 135 * 10 + 7 * 25 = 1350 + 175 = 1525
        // ------------------------------------------------------------------
        @(negedge clk);
        counting_active = 1'b1;
        row_valid       = 1'b1;
        row_is_empty    = 1'b0;
        row_scale_shift = 10'd266;
        @(posedge clk);
        #1;
        row_valid = 1'b0;
        send_uop(14'd0, 1'b0, 1'b1, 9'd0, 1'b1, 7'd64, 1'b0); // q=135 -> q=7 (d=64: 1 gap clk)
        send_uop(14'd1, 1'b0, 1'b1, 9'd0, 1'b1, 7'd3,  1'b1); // q=7 end     (d=3:  1 gap clk)
        while (!res_valid) begin @(posedge clk); #1; end
        check_cond(res_unscaled === $signed(64'sd1525), "T5A sparse d=64,d=3 res_unscaled == 1525");
        @(posedge clk);
        #1;
        check_cond(cnt_idle == 1 && cnt_exec == 2 && cnt_gap == 2 && cnt_out == 1,
                   "T5A exact 2 ST_GAP_SHIFT clocks for d_1=64 (1) + d_0=3 (1)");
        @(negedge clk);
        counting_active = 1'b0;
        @(posedge clk);

        // ------------------------------------------------------------------
        // TEST 5B: Maximal Odd Bin q_0 = 255 (d_0 = 127 = 7'b1111111)
        //   Bit 0 consumed in ST_EXEC + popcount(127 >> 1) = 6 ST_GAP_SHIFT clocks!
        //   2 uops in group: (10 + 25) << 0 = 35 -> 255 * 35 = 8925. Total = 1+2+6+1 = 10 clocks.
        // ------------------------------------------------------------------
        @(negedge clk);
        counting_active = 1'b1;
        row_valid       = 1'b1;
        row_is_empty    = 1'b0;
        row_scale_shift = 10'd266;
        @(posedge clk);
        #1;
        row_valid = 1'b0;
        send_uop(14'd0, 1'b0, 1'b0, 9'd0, 1'b0, 7'd0,   1'b0);
        send_uop(14'd1, 1'b0, 1'b1, 9'd0, 1'b1, 7'd127, 1'b1);
        while (!res_valid) begin @(posedge clk); #1; end
        check_cond(res_unscaled === $signed(64'sd8925), "T5B max bin q=255 res_unscaled == 8925");
        @(posedge clk);
        #1;
        check_cond(cnt_idle == 1 && cnt_exec == 2 && cnt_gap == 6 && cnt_out == 1,
                   "T5B max bin q=255 exact 10 clocks (1 IDLE + 2 EXEC + 6 GAP + 1 OUT)");
        @(negedge clk);
        counting_active = 1'b0;
        @(posedge clk);

        // ------------------------------------------------------------------
        // TEST 6: Catastrophic Signed Cancellation to -1 with Bubbles & Backpressure
        //   q=15: -X[6] (-50000 << 2 = -200000) -> 15 * (-200000) = -3,000,000
        //   q=3:  +X[7] (+49999 << 1 = +99998) + (+1 << 1 = +2) = +100000 -> wait:
        //         Let's cancel 3 * (+50000) - 3 * (+50000) - 1 * (+1) = -1!
        //   q=3: (+X[6]=50000 << 4) - (+X[6]=50000 << 4) = 0, d=1 -> q=1: -X[10]=-1 << 0 -> -1!
        //   Better: cancel across distinct odd bins!
        //   q=5: -X[3] (-100 << 0) = -500
        //   q=3: +X[3] (+100 << 0) + (+X[1]=25 << 1 = +50) = +150 -> 3 * 150 = +450 (sum = -50)
        //   q=1: +X[7] (+49999) - X[6] (-50000) + (+50) = +49 -> total = -500 + 450 + 49 = -1!
        // ------------------------------------------------------------------
        @(negedge clk);
        counting_active = 1'b1;
        res_ready       = 1'b0; // Hold backpressure low initially!
        row_valid       = 1'b1;
        row_is_empty    = 1'b0;
        row_scale_shift = 10'd266; // -1 * 2^(266-266) = -1.0 = 0xbf80
        @(posedge clk);
        #1;
        row_valid = 1'b0;

        send_uop(14'd3, 1'b1, 1'b1, 9'd0, 1'b1, 7'd1, 1'b0); // q=5: -100 (d=1 -> q=3)
        // Inject 2-cycle uop_valid bubble
        repeat (2) @(posedge clk);
        send_uop(14'd3, 1'b0, 1'b1, 9'd0, 1'b0, 7'd0, 1'b0); // q=3 group 1: +100
        repeat (1) @(posedge clk); // 1-cycle bubble between groups
        send_uop(14'd1, 1'b0, 1'b1, 9'd1, 1'b1, 7'd1, 1'b0); // q=3 group 2: +25<<1=+50 (d=1 -> q=1)
        // q=1: +49999 - 50000 + (25<<1) = +49
        send_uop(14'd7, 1'b0, 1'b0, 9'd0, 1'b0, 7'd0, 1'b0);
        repeat (2) @(posedge clk); // 2-cycle bubble mid-group
        send_uop(14'd6, 1'b1, 1'b1, 9'd0, 1'b0, 7'd0, 1'b0); // group 1 of q=1: -1
        send_uop(14'd1, 1'b0, 1'b1, 9'd1, 1'b1, 7'd0, 1'b1); // group 2 of q=1: +50 -> bin=+49, row=-1!

        #1;
        check_cond(res_valid === 1'b1, "T6 cancellation res_valid under res_ready=0");
        held_res  = res_unscaled;
        held_bf16 = tile_bf16_out;
        check_cond(held_res === -{{(ACC_W-1){1'b0}}, 1'b1}, "T6 exact signed cancellation to -1");
        check_cond(held_bf16 === 16'hbf80, "T6 exact BF16 -1.0 (0xbf80)");
        // Hold backpressure for 4 cycles and verify outputs stay stable
        repeat (4) begin
            @(posedge clk);
            #1;
            check_cond(res_valid === 1'b1 && res_unscaled === held_res && tile_bf16_out === held_bf16,
                       "T6 output stability under multi-cycle res_ready=0 backpressure");
        end
        @(negedge clk);
        res_ready = 1'b1;
        @(posedge clk);
        #1;
        check_cond(res_valid === 1'b0, "T6 res_valid clears cleanly after res_ready handshake");
        check_cond(cnt_gap == 0 && cnt_out == 5, "T6 0 GAP clocks + 5 ST_OUT backpressure clocks");
        @(negedge clk);
        counting_active = 1'b0;
        @(posedge clk);

        // ------------------------------------------------------------------
        // TEST 7: Full-Range 576-Bit Exponent Span Cancellation (when ACC_W == 576)
        //   (3 * 2^260 - 3 * 2^260 + 1 * 1) at scale_shift = 266 -> +1.0 (0x3f80)
        // ------------------------------------------------------------------
        if (ACC_W >= 576) begin
            @(negedge clk);
            counting_active = 1'b1;
            row_valid       = 1'b1;
            row_is_empty    = 1'b0;
            row_scale_shift = 10'd266;
            @(posedge clk);
            #1;
            row_valid = 1'b0;
            send_uop(14'd10, 1'b0, 1'b0, 9'd260, 1'b0, 7'd0, 1'b0); // +1 at shift 260
            send_uop(14'd10, 1'b1, 1'b1, 9'd260, 1'b1, 7'd1, 1'b0); // -1 at shift 260 (q=3 -> q=1)
            send_uop(14'd10, 1'b0, 1'b1, 9'd0,   1'b1, 7'd0, 1'b1); // +1 at shift 0   (q=1)
            #1;
            exp_val = {{(ACC_W-1){1'b0}}, 1'b1};
            check_cond(res_valid === 1'b1 && res_unscaled === exp_val && tile_bf16_out === 16'h3f80,
                       "T7 576-bit wide shift=260 exact cancellation to +1.0 (0x3f80)");
            @(posedge clk);
            @(negedge clk);
            counting_active = 1'b0;
            @(posedge clk);
        end

        // ------------------------------------------------------------------
        // TEST 8: Direct bf16_round_exact IEEE-754 Ties-to-Even / Subnormal / Inf Suite
        // ------------------------------------------------------------------
        check_direct_round(550'sd0, 16'h0000, "RNE exact zero -> +0.0");
        check_direct_round(550'sd1, 16'h0000, "RNE tiny +2^-266 -> +0.0");
        check_direct_round(-550'sd1, 16'h8000, "RNE tiny -2^-266 -> -0.0");
        check_direct_round((550'sd1 <<< 132), 16'h0000, "RNE subnormal 0.5 ULP tie to even 0");
        check_direct_round(-(550'sd1 <<< 132), 16'h8000, "RNE negative subnormal 0.5 ULP tie to -0.0");
        check_direct_round((550'sd1 <<< 132) + 550'sd1, 16'h0001, "RNE subnormal 0.5 ULP + sticky -> 0x0001");
        check_direct_round((550'sd3 <<< 132), 16'h0002, "RNE subnormal 1.5 ULP odd tie -> even 0x0002");
        check_direct_round((550'sd255 <<< 132), 16'h0080, "RNE max subnormal + 0.5 ULP carry -> min normal 0x0080");
        check_direct_round((550'sd1 <<< 266), 16'h3f80, "RNE +1.0 -> 0x3f80");
        check_direct_round(-(550'sd1 <<< 266), 16'hbf80, "RNE -1.0 -> 0xbf80");
        check_direct_round((550'sd1 <<< 266) + (550'sd1 <<< 258), 16'h3f80, "RNE 1.0 + 0.5 ULP tie -> even 0x3f80");
        check_direct_round((550'sd1 <<< 266) + (550'sd1 <<< 258) + 550'sd1, 16'h3f81, "RNE 1.0 + 0.5 ULP + sticky -> 0x3f81");
        check_direct_round((550'sd1 <<< 266) + (550'sd3 <<< 258), 16'h3f82, "RNE 1.0 + 1.5 ULP odd tie -> even 0x3f82");
        check_direct_round((550'sd255 <<< 386), 16'h7f7f, "RNE max finite BF16 -> 0x7f7f");
        check_direct_round(-(550'sd255 <<< 386), 16'hff7f, "RNE negative max finite BF16 -> 0xff7f");
        check_direct_round((550'sd511 <<< 385), 16'h7f80, "RNE max finite + 0.5 ULP carry -> +Inf 0x7f80");
        check_direct_round(-(550'sd511 <<< 385), 16'hff80, "RNE -max finite - 0.5 ULP carry -> -Inf 0xff80");
        check_direct_round((550'sd1 <<< 394), 16'h7f80, "RNE direct 2^128 overflow -> +Inf 0x7f80");
        check_direct_round(-(550'sd1 <<< 394), 16'hff80, "RNE direct -2^128 overflow -> -Inf 0xff80");

        $display("RTL_SIM_RESULT ACC_W=%0d SRC_W=%0d PASS=%0d FAIL=%0d", ACC_W, SRC_W, pass_count, fail_count);
        if (fail_count != 0) begin
            $fatal(1, "tb_resident_plan_tile failed with %0d errors", fail_count);
        end
        $finish;
    end
endmodule
