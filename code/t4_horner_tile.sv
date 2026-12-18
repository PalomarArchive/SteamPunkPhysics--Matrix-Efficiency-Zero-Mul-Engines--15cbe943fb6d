`timescale 1ns/1ps
// t4_horner_tile (t4_horner_tile.sv)
//
// Synthesizable Zero-DSP, Zero-BRAM Row-Accumulation Datapath for SharedTernaryHornerT4.
//
// Consumes a prepared 4-slot-per-clock signed ternary table value stream:
//   - Summing up to 4 signed slot values per clock in a balanced 2-level
//     combinational 4-input adder tree into `plane_sum`.
//   - On `plane_last`, folding `acc <= ((acc + plane_total) <<< plane_shift)`
//     in 1 single clock (0 stall cycles between planes and 0 bubble clocks
//     between back-to-back rows).
//   - Retains only two ACC_WIDTH-bit datapath registers (`acc` and `plane_sum`:
//     16 B at ACC_WIDTH=64, 32 B at ACC_WIDTH=128, 144 B at ACC_WIDTH=576),
//     synthesizing to 0 DSP48E1 multiplier blocks and 0 internal RAMB18E1/36E1 BRAMs.

module t4_horner_tile #(
    parameter integer ACC_WIDTH = 128
)(
    input  wire                         clk,
    input  wire                         rst,

    // Prepared 4-slot-per-clock signed ternary table value stream
    input  wire                         in_valid,
    output wire                         in_ready,
    input  wire signed [ACC_WIDTH-1:0]  slot_val_0,
    input  wire signed [ACC_WIDTH-1:0]  slot_val_1,
    input  wire signed [ACC_WIDTH-1:0]  slot_val_2,
    input  wire signed [ACC_WIDTH-1:0]  slot_val_3,
    input  wire                         slot_neg_0,
    input  wire                         slot_neg_1,
    input  wire                         slot_neg_2,
    input  wire                         slot_neg_3,
    input  wire [3:0]                   valid_mask,
    input  wire                         plane_last,
    input  wire [8:0]                   plane_shift,
    input  wire                         row_last,

    // Completed unscaled row numerator output stream
    output reg                          res_valid,
    input  wire                         res_ready,
    output wire signed [ACC_WIDTH-1:0]  res_unscaled
);
    reg signed [ACC_WIDTH-1:0] acc;
    reg signed [ACC_WIDTH-1:0] plane_sum;

    assign in_ready     = !res_valid || res_ready;
    assign res_unscaled = acc;

    wire signed [ACC_WIDTH-1:0] term_0 = valid_mask[0]
        ? (slot_neg_0 ? -slot_val_0 : slot_val_0)
        : {ACC_WIDTH{1'b0}};
    wire signed [ACC_WIDTH-1:0] term_1 = valid_mask[1]
        ? (slot_neg_1 ? -slot_val_1 : slot_val_1)
        : {ACC_WIDTH{1'b0}};
    wire signed [ACC_WIDTH-1:0] term_2 = valid_mask[2]
        ? (slot_neg_2 ? -slot_val_2 : slot_val_2)
        : {ACC_WIDTH{1'b0}};
    wire signed [ACC_WIDTH-1:0] term_3 = valid_mask[3]
        ? (slot_neg_3 ? -slot_val_3 : slot_val_3)
        : {ACC_WIDTH{1'b0}};

    // Balanced 2-level combinational 4-input signed adder tree
    wire signed [ACC_WIDTH-1:0] pair_01     = term_0 + term_1;
    wire signed [ACC_WIDTH-1:0] pair_23     = term_2 + term_3;
    wire signed [ACC_WIDTH-1:0] beat_sum    = pair_01 + pair_23;

    // Zero-bubble row transition: when retiring a completed row on the same edge
    // that beat 0 of the next row is accepted, treat outgoing acc as cleared.
    wire signed [ACC_WIDTH-1:0] eff_acc     = res_valid ? {ACC_WIDTH{1'b0}} : acc;
    wire signed [ACC_WIDTH-1:0] plane_total = plane_sum + beat_sum;
    wire signed [ACC_WIDTH-1:0] horner_sum  = eff_acc + plane_total;
    wire signed [ACC_WIDTH-1:0] shifted_acc = horner_sum <<< plane_shift;

    always @(posedge clk) begin
        if (rst) begin
            acc       <= {ACC_WIDTH{1'b0}};
            plane_sum <= {ACC_WIDTH{1'b0}};
            res_valid <= 1'b0;
        end else begin
            if (in_valid && in_ready) begin
                if (plane_last) begin
                    acc       <= shifted_acc;
                    plane_sum <= {ACC_WIDTH{1'b0}};
                    res_valid <= row_last;
                end else begin
                    if (res_valid) begin
                        acc <= {ACC_WIDTH{1'b0}};
                    end
                    plane_sum <= plane_total;
                    res_valid <= 1'b0;
                end
            end else if (res_valid && res_ready) begin
                acc       <= {ACC_WIDTH{1'b0}};
                plane_sum <= {ACC_WIDTH{1'b0}};
                res_valid <= 1'b0;
            end
        end
    end
endmodule
