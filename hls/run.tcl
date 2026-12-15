if {![info exists ::env(HLS_PART)] || $::env(HLS_PART) eq ""} {
    set ::env(HLS_PART) xck26-sfvc784-2LV-c
}
set root [file dirname [file dirname [file normalize [info script]]]]
cd $root
file mkdir build
cd build
set top decode_attention
set project $top
set design_flags ""
set test_flags ""
if {[info exists ::env(HLS_PACKED)] && $::env(HLS_PACKED) eq "1"} {
    set top decode_attention_packed
    set project $top
    set test_flags "-DDECODE_PACKED_TEST"
    if {[info exists ::env(HLS_TILE_TOKENS)] && $::env(HLS_TILE_TOKENS) ne ""} {
        set tile $::env(HLS_TILE_TOKENS)
        if {$tile ni {4 8 16}} {
            error "HLS_TILE_TOKENS must be 4, 8, or 16"
        }
        set project ${top}_t${tile}
        set design_flags "-DDECODE_TILE_TOKENS=$tile"
    }
    if {[info exists ::env(HLS_TILE_LUTRAM)] && $::env(HLS_TILE_LUTRAM) eq "1"} {
        append project "_lutram"
        append design_flags " -DDECODE_TILE_LUTRAM"
    }
}
if {[info exists ::env(HLS_HEAD_DIM)] && $::env(HLS_HEAD_DIM) ne ""} {
    set dimension $::env(HLS_HEAD_DIM)
    if {$dimension ni {32 128 256} || ($dimension != 32 && $top ne "decode_attention_packed")} {
        error "HLS_HEAD_DIM must be 32, or 128/256 with HLS_PACKED=1"
    }
    if {$dimension != 32} {
        append project "_d${dimension}"
        append design_flags " -DDECODE_HEAD_DIM=$dimension"
        append test_flags " -DDECODE_HEAD_DIM=$dimension"
    }
}
if {[info exists ::env(HLS_HOIST_INT8_SCALE)] && $::env(HLS_HOIST_INT8_SCALE) eq "1"} {
    if {$top ne "decode_attention_packed" || ![info exists dimension] || $dimension == 32} {
        error "HLS_HOIST_INT8_SCALE requires HLS_PACKED=1 and HLS_HEAD_DIM=128 or 256"
    }
    append project "_hoist"
    append design_flags " -DDECODE_HOIST_INT8_SCALE"
}
if {[info exists ::env(HLS_SWEEP_ONLY)] && $::env(HLS_SWEEP_ONLY) eq "1"} {
    append test_flags " -DDECODE_SWEEP_ONLY"
}
if {[info exists ::env(HLS_SHORT_SWEEP)] && $::env(HLS_SHORT_SWEEP) eq "1"} {
    append test_flags " -DDECODE_SWEEP_ONLY -DDECODE_SHORT_SWEEP"
}
if {[info exists ::env(HLS_COMPARE_512_ONLY)] && $::env(HLS_COMPARE_512_ONLY) eq "1"} {
    append test_flags " -DDECODE_SWEEP_ONLY -DDECODE_COMPARE_512_ONLY"
}
set source_top $top
if {[info exists ::env(HLS_GQA_PAIR)] && $::env(HLS_GQA_PAIR) eq "1"} {
    if {$top ne "decode_attention_packed" || ![info exists dimension] || $dimension != 128} {
        error "HLS_GQA_PAIR requires HLS_PACKED=1 and HLS_HEAD_DIM=128"
    }
    set top decode_attention_packed_gqa2
    append project "_gqa2"
    append design_flags " -DDECODE_GQA_PAIR"
    append test_flags " -DDECODE_GQA_PAIR -DDECODE_GQA_CASES"
}
if {[info exists ::env(HLS_GQA_ABLATION)] && $::env(HLS_GQA_ABLATION) eq "1"} {
    if {$source_top ne "decode_attention_packed" || ![info exists dimension] || $dimension != 128} {
        error "HLS_GQA_ABLATION requires HLS_PACKED=1 and HLS_HEAD_DIM=128"
    }
    append project "_ablation"
    if {$top eq $source_top} {
        append test_flags " -DDECODE_GQA_CASES"
    }
}
if {[info exists ::env(HLS_PROJECT_NAME)] && $::env(HLS_PROJECT_NAME) ne ""} {
    if {![regexp {^[A-Za-z][A-Za-z0-9_]{0,15}$} $::env(HLS_PROJECT_NAME)]} {
        error "HLS_PROJECT_NAME needs 1-16 letters/digits/underscores and begins with a letter"
    }
    set project $::env(HLS_PROJECT_NAME)
}
if {[info exists ::env(HLS_ASYM_KV)] && $::env(HLS_ASYM_KV) eq "1"} {
    if {$top ne "decode_attention_packed_gqa2"} {
        error "HLS_ASYM_KV requires HLS_GQA_PAIR=1"
    }
    if {![info exists ::env(HLS_PROJECT_NAME)] || $::env(HLS_PROJECT_NAME) eq ""} {
        append project "_asym"
    }
    append design_flags " -DDECODE_ASYM_KV"
    append test_flags " -DDECODE_ASYM_KV"
}
open_project -reset $project
set_top $top
add_files [file join $root src ${source_top}.cpp] -cflags $design_flags
add_files -tb [file join $root tests test_decode_attention.cpp] -cflags $test_flags
open_solution -reset solution1
set_part $::env(HLS_PART)
create_clock -period 10 -name default
csim_design
set run_cosim [expr {[info exists ::env(HLS_COSIM)] && $::env(HLS_COSIM) eq "1"}]
set run_synth [expr {[info exists ::env(HLS_SYNTH)] && $::env(HLS_SYNTH) eq "1"}]
if {$run_synth || $run_cosim} {
    csynth_design
}
if {$run_cosim} {
    cosim_design -rtl verilog -tool xsim
}
exit
