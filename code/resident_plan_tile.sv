`timescale 1ns/1ps
// ResidentBinStreamTile (resident_plan_tile.sv)
//
// Synthesizable Zero-DSP, Zero-Bucket-BRAM BF16 Row-Streaming Hardware Tile.
//
// Eliminates the 128-bin wide-accumulator SRAM (128 x 576-bit = 73,728 bits
// across wide dual-port BRAMs: 16 RAMB18E1 36-bit SDP primitives for full
// 128 x 576-bit width, 16 * 36 = 576; 15 primitives at 536-bit single-row
// width; 4 primitives per tile at 128-bit narrow width, versus 0 bucket BRAMs
// in ResidentBinStreamTile) and per-cell read-modify-write bottleneck of
// conventional 128-odd-significand bucketed inner-product hardware:
//   1. Frozen row weights are pre-sorted into a resident stream ordered by
//      DESCENDING occupied odd significand q_{r-1} > ... > q_0 in {255..1}.
//   2. Within each occupied odd bin, operands sharing the same relative exponent
//      shift are summed BEFORE shifting (1 shift per group instead of 1 per cell),
//      reading from a prepared input + shared-subset-DAG SRAM bank of width SRC_W.
//   3. Because each occupied odd bin completes before the next odd bin begins,
//      all 128 wide bucket RAM entries vanish: only scalar datapath registers
//      (`group_acc`, `bin_acc`, `running_prefix`, `running_fold`) remain, using
//      ZERO DSP multiplier blocks and ZERO wide-bucket BRAMs.
//   4. Zero-stall adjacent-bin & factored set-bit gap fold:
//        sum_t q_t * S_t = running_prefix_final + sum_t (2 * d_t) * running_prefix_t,
//      where d_t = (q_t - q_{t-1})/2 (and d_0 = (q_0 - 1)/2). Bit 0 of d_t
//      (covering all adjacent odd bins d_t == 1 as well as odd multi-bin gaps)
//      folds directly inside ST_EXEC in zero stall clocks (`next_prefix <<< 1`).
//      Only when d_t >= 2 does ST_GAP_SHIFT step over the remaining set bits
//      k >= 1 of gap_rem[6:1] via a CTZ priority mux in popcount(d_t >> 1) clocks
//      (0 stall clocks for d_t = 0 or 1; 1 clock for d_t = 2, 3, or 64).

module ResidentBinStreamTile #(
    parameter integer SRC_W   = 64,   // Certified source/DAG word width (parameterizable up to 576)
    parameter integer ACC_W   = 128,  // Unscaled row fold accumulator width (parameterizable up to 576)
    parameter integer SCALE_W = 10,   // Common (e_min + s_min) scale shift width (0..520)
    parameter integer ADDR_W  = 14    // Address width into prepared source + shared subset-DAG SRAM
)(
    input  wire                     clk,
    input  wire                     rst,

    // Row header stream (1 descriptor per output row)
    input  wire                     row_valid,
    output wire                     row_ready,
    input  wire [SCALE_W-1:0]       row_scale_shift, // e_min + s_min
    input  wire                     row_is_empty,

    // Resident plan micro-op stream (1 micro-op per clock during active row)
    input  wire                     uop_valid,
    output wire                     uop_ready,
    input  wire [ADDR_W-1:0]        uop_src_addr,    // < K: X[col]; >= K: shared DAG T[node]
    input  wire                     uop_negate,      // 1 = subtract operand, 0 = add operand
    input  wire                     uop_group_last,  // Last operand of current (odd, rel_shift) group
    input  wire [8:0]               uop_rel_shift,   // Applied ONCE when uop_group_last == 1
    input  wire                     uop_bin_last,    // Last group of current occupied odd bin
    input  wire [6:0]               uop_half_gap,    // d_t = (q_t - q_{t-1})/2 (or (q_0-1)/2 on row_last)
    input  wire                     uop_row_last,    // Last micro-op of the row

    // Read port to prepared Source + Shared Subset-DAG SRAM
    output wire [ADDR_W-1:0]        src_rd_addr,
    input  wire signed [SRC_W-1:0]  src_rd_data,

    // Completed unscaled row numerator + scale exponent output (feeds combinational BF16 rounder)
    output reg                      res_valid,
    input  wire                     res_ready,
    output reg  signed [ACC_W-1:0]  res_unscaled,
    output reg  [SCALE_W-1:0]       res_scale_shift
);
    localparam [1:0] ST_IDLE      = 2'd0,
                     ST_EXEC      = 2'd1,
                     ST_GAP_SHIFT = 2'd2,
                     ST_OUT       = 2'd3;

    reg [1:0]               state;
    reg [SCALE_W-1:0]       held_scale;
    reg signed [ACC_W-1:0]  group_acc;
    reg signed [ACC_W-1:0]  bin_acc;
    reg signed [ACC_W-1:0]  running_prefix;
    reg signed [ACC_W-1:0]  running_fold;
    reg [6:0]               gap_rem;
    reg                     pending_row_last;

    assign src_rd_addr = uop_src_addr;
    assign row_ready   = (state == ST_IDLE);
    assign uop_ready   = (state == ST_EXEC);

    wire signed [ACC_W-1:0] ext_src       = {{(ACC_W-SRC_W){src_rd_data[SRC_W-1]}}, src_rd_data};
    wire signed [ACC_W-1:0] signed_src    = uop_negate ? -ext_src : ext_src;
    wire signed [ACC_W-1:0] next_group    = group_acc + signed_src;
    wire signed [ACC_W-1:0] shifted_group = next_group <<< uop_rel_shift;
    wire signed [ACC_W-1:0] next_bin      = bin_acc + shifted_group;
    wire signed [ACC_W-1:0] next_prefix   = running_prefix + next_bin;
    wire signed [ACC_W-1:0] next_fold_adj = running_fold + (next_prefix <<< 1);

    // 7-bit CTZ priority mux locating lowest set bit k of gap_rem[6:0] (0 multipliers, 0 DSPs)
    reg [2:0] gap_ctz;
    always @(*) begin
        if      (gap_rem[0]) gap_ctz = 3'd0;
        else if (gap_rem[1]) gap_ctz = 3'd1;
        else if (gap_rem[2]) gap_ctz = 3'd2;
        else if (gap_rem[3]) gap_ctz = 3'd3;
        else if (gap_rem[4]) gap_ctz = 3'd4;
        else if (gap_rem[5]) gap_ctz = 3'd5;
        else                 gap_ctz = 3'd6;
    end

    wire [6:0]              next_gap_rem = gap_rem & (gap_rem - 7'd1);
    wire signed [ACC_W-1:0] gap_term     = running_prefix <<< (gap_ctz + 3'd1);
    wire signed [ACC_W-1:0] next_fold    = running_fold + gap_term;

    always @(posedge clk) begin
        if (rst) begin
            state            <= ST_IDLE;
            held_scale       <= {SCALE_W{1'b0}};
            group_acc        <= {ACC_W{1'b0}};
            bin_acc          <= {ACC_W{1'b0}};
            running_prefix   <= {ACC_W{1'b0}};
            running_fold     <= {ACC_W{1'b0}};
            gap_rem          <= 7'd0;
            pending_row_last <= 1'b0;
            res_valid        <= 1'b0;
            res_unscaled     <= {ACC_W{1'b0}};
            res_scale_shift  <= {SCALE_W{1'b0}};
        end else begin
            case (state)
                ST_IDLE: begin
                    if (row_valid) begin
                        held_scale       <= row_scale_shift;
                        group_acc        <= {ACC_W{1'b0}};
                        bin_acc          <= {ACC_W{1'b0}};
                        running_prefix   <= {ACC_W{1'b0}};
                        running_fold     <= {ACC_W{1'b0}};
                        gap_rem          <= 7'd0;
                        pending_row_last <= 1'b0;
                        if (row_is_empty) begin
                            res_unscaled    <= {ACC_W{1'b0}};
                            res_scale_shift <= {SCALE_W{1'b0}};
                            res_valid       <= 1'b1;
                            state           <= ST_OUT;
                        end else begin
                            state <= ST_EXEC;
                        end
                    end
                end

                ST_EXEC: begin
                    if (uop_valid) begin
                        if (!uop_group_last) begin
                            // Accumulate unshifted group members (zero shift activity)
                            group_acc <= next_group;
                        end else begin
                            // Group complete: apply relative shift once and clear group_acc
                            group_acc <= {ACC_W{1'b0}};
                            if (!uop_bin_last) begin
                                bin_acc <= next_bin;
                            end else begin
                                // Occupied odd bin complete: update running_prefix.
                                // [DEPRECATED STALL REMOVED]: Routing adjacent odd bins (uop_half_gap == 7'd1)
                                // through ST_GAP_SHIFT wasted 1 stall clock per adjacent bin (~97.5K-294K
                                // clocks/drive). Consuming uop_half_gap[0] directly in ST_EXEC via next_fold_adj
                                // retires both d_t == 0 and d_t == 1 with zero stall clocks; ST_GAP_SHIFT steps
                                // strictly over remaining high bits uop_half_gap[6:1] in popcount(d_t >> 1) clocks.
                                bin_acc        <= {ACC_W{1'b0}};
                                running_prefix <= next_prefix;
                                if (uop_half_gap[6:1] == 6'd0) begin
                                    if (uop_row_last) begin
                                        res_unscaled    <= next_prefix + (uop_half_gap[0] ? next_fold_adj : running_fold);
                                        res_scale_shift <= held_scale;
                                        res_valid       <= 1'b1;
                                        state           <= ST_OUT;
                                    end else if (uop_half_gap[0]) begin
                                        running_fold <= next_fold_adj;
                                    end
                                end else begin
                                    if (uop_half_gap[0]) begin
                                        running_fold <= next_fold_adj;
                                    end
                                    gap_rem          <= {uop_half_gap[6:1], 1'b0};
                                    pending_row_last <= uop_row_last;
                                    state            <= ST_GAP_SHIFT;
                                end
                            end
                        end
                    end
                end

                ST_GAP_SHIFT: begin
                    // Sparse set-bit gap fold: exactly popcount(uop_half_gap >> 1) clocks
                    // (0 clocks for d_t <= 1; 1 clock for d_t = 2, 3, or 64), zero DSPs, zero wide RAM
                    running_fold <= next_fold;
                    gap_rem      <= next_gap_rem;
                    if (next_gap_rem == 7'd0) begin
                        if (pending_row_last) begin
                            res_unscaled    <= running_prefix + next_fold;
                            res_scale_shift <= held_scale;
                            res_valid       <= 1'b1;
                            state           <= ST_OUT;
                        end else begin
                            state <= ST_EXEC;
                        end
                    end
                end

                ST_OUT: begin
                    if (res_ready) begin
                        res_valid <= 1'b0;
                        state     <= ST_IDLE;
                    end
                end
            endcase
        end
    end
endmodule
