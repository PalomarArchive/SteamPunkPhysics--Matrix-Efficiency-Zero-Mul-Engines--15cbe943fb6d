`timescale 1ns/1ps
// bf16_round_exact.sv
//
// Combinational exact signed 2^-266 integer-to-BF16 IEEE-754 ties-to-even (RNE)
// hardware formatter. Zero canonicalizes to +0 (16'h0000); negative nonzero
// values below half the smallest BF16 subnormal round to -0 (16'h8000); finite
// overflows saturate cleanly to +/-Inf (16'h7f80 / 16'hff80).

module bf16_round_exact #(parameter integer W = 550)(
    input  wire signed [W-1:0] numerator,
    output wire        [15:0]  rounded
);
    wire         negative  = numerator[W-1];
    wire [W-1:0] magnitude = negative ? -numerator : numerator;

    // 2^140 numerator units equals the smallest normal BF16 value (2^-126).
    // Pinning the leading bit position at 140 for tinier magnitudes gives
    // subnormal outputs their fixed quantum of 2^133 numerator units (2^-133).
    reg [$clog2(W)-1:0] position;
    integer bit_index;
    always @* begin
        position = 140;
        for (bit_index = 141; bit_index < W; bit_index = bit_index + 1)
            if (magnitude[bit_index]) position = bit_index[$clog2(W)-1:0];
    end

    wire [W-1:0] normalized = magnitude << (W - 1 - position);
    wire [7:0]   kept       = normalized[W-1 -: 8];
    wire         guard_bit  = normalized[W-9];
    wire         sticky     = |normalized[W-10:0];
    wire         increment  = guard_bit && (sticky || kept[0]);

    // Adding the hidden leading bit into the biased exponent base assembles
    // exponent and fraction together; rounding carries cleanly across subnormal
    // -> normal and max-finite -> Inf boundaries.
    wire [15:0] encoded = (({{(16-$clog2(W)){1'b0}}, position} - 16'd140) << 7) + {8'd0, kept} + {15'd0, increment};
    assign rounded = {negative, (position >= 394 || encoded >= 16'h7f80)
                                ? 15'h7f80 : encoded[14:0]};
endmodule
