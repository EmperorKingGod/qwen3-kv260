set root [file dirname [file dirname [file normalize [info script]]]]
set top qwen3_gqa2
set src gqa_top.cpp
set name g
set flags -DGQA_ONLY
set design_flags ""
if {[info exists ::env(ACCEL_IP)] && $::env(ACCEL_IP) eq "gemv"} {
    set top qwen3_w8_gemv
    set src gemv_top.cpp
    set name m
    set flags -DGEMV_ONLY
}
if {[info exists ::env(ACCEL_IP)] && $::env(ACCEL_IP) ni {gqa gemv}} {
    error "ACCEL_IP must be gqa or gemv"
}
if {$top eq "qwen3_gqa2"} {
    set shared [file join $root src]
    if {![file isfile [file join $shared decode_attention_packed_core.h]]} {
        set shared [file normalize [file join $root .. src]]
    }
    if {![file isfile [file join $shared decode_attention_packed_core.h]]} {
        error "Shared GQA headers are missing. Use build_hardware.ps1 to stage them."
    }
    set design_flags "-I\"$shared\""
    foreach {option macro} {
        ACCEL_GQA_PARALLEL_KV_READ DECODE_PARALLEL_KV_READ
        ACCEL_GQA_ROW_INTERLEAVED_DOT DECODE_ROW_INTERLEAVED_DOT
        ACCEL_GQA_INTERLEAVED_DOT DECODE_INTERLEAVED_DOT
        ACCEL_GQA_SINGLE_EXP DECODE_SINGLE_SOFTMAX_EXP
    } {
        if {[info exists ::env($option)] && $::env($option) eq "1"} {
            append design_flags " -D$macro"
        }
    }
    if {[info exists ::env(ACCEL_GQA_SMOKE)] && $::env(ACCEL_GQA_SMOKE) eq "1"} {
        append flags " -DGQA_SMOKE"
    }
}
set part xck26-sfvc784-2LV-c
if {[info exists ::env(HLS_PART)]} {set part $::env(HLS_PART)}
file mkdir [file join $root build]
cd [file join $root build]
open_project -reset $name
set_top $top
add_files [file join $root src $src] -cflags $design_flags
add_files -tb [file join $root tests kernels.cpp] -cflags $flags
open_solution -reset s
set_part $part
create_clock -period 10 -name default
csim_design
if {[info exists ::env(ACCEL_SYNTH)] && $::env(ACCEL_SYNTH) eq "1"} {
    csynth_design
    if {[info exists ::env(ACCEL_COSIM)] && $::env(ACCEL_COSIM) eq "1"} {
        cosim_design -rtl verilog -tool xsim
    }
    export_design -format ip_catalog
}
exit
