# Import both HLS IP outputs then create the KV260 PS/PL hardware design.
# Vivado -mode batch -source hls/build_overlay.tcl
# Optional: env ACCEL_BITSTREAM=1 synthesizes/implements and writes bit/hwh.
set root [file dirname [file dirname [file normalize [info script]]]]
set output [file join $root build overlay]
if {[info exists ::env(ACCEL_OVERLAY_DIR)] && $::env(ACCEL_OVERLAY_DIR) ne ""} {
    set output [file normalize $::env(ACCEL_OVERLAY_DIR)]
}
set part xck26-sfvc784-2LV-c
set repos [list [file join $root build g s impl ip] [file join $root build m s impl ip]]
foreach p $repos {
    if {![file exists [file join $p component.xml]]} {
        error "Build and export both HLS IPs before creating the block design: missing $p"
    }
}
if {[file exists [file join $output qacc.xpr]]} {error "Existing overlay project; choose a fresh build copy"}
set boards [get_board_parts -quiet *kv260*]
if {[info exists ::env(KV260_BOARD_PART)]} {set boards [get_board_parts -quiet $::env(KV260_BOARD_PART)]}
if {![llength $boards]} {error "KV260 board files are missing; install the KV260 board preset"}
create_project qacc $output -part $part
set_property board_part [lindex [lsort -dictionary $boards] end] [current_project]
set_property ip_repo_paths $repos [current_project]
update_ip_catalog
create_bd_design qacc_system
create_bd_cell -type ip -vlnv xilinx.com:ip:zynq_ultra_ps_e:* ps
apply_bd_automation -rule xilinx.com:bd_rule:zynq_ultra_ps_e \
    -config {apply_board_preset 1} [get_bd_cells ps]
set_property -dict [list CONFIG.PSU__USE__M_AXI_GP0 {1} CONFIG.PSU__USE__M_AXI_GP1 {0} CONFIG.PSU__USE__S_AXI_GP2 {1}] [get_bd_cells ps]
create_bd_cell -type ip -vlnv xilinx.com:ip:proc_sys_reset:* resets
set_property CONFIG.C_EXT_RESET_HIGH {0} [get_bd_cells resets]
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* control
set_property -dict [list CONFIG.NUM_SI {1} CONFIG.NUM_MI {2}] [get_bd_cells control]
create_bd_cell -type ip -vlnv xilinx.com:ip:smartconnect:* memory
set_property -dict [list CONFIG.NUM_SI {6} CONFIG.NUM_MI {1}] [get_bd_cells memory]
foreach accel {qwen3_gqa2 qwen3_w8_gemv} {
    set defs [get_ipdefs -all -quiet *:$accel:*]
    if {![llength $defs]} {error "Could not find packaged $accel"}
    create_bd_cell -type ip -vlnv [lindex $defs 0] ${accel}_0
}
set clk [get_bd_pins ps/pl_clk0]
set rst [get_bd_pins resets/peripheral_aresetn]
connect_bd_net $clk [get_bd_pins ps/maxihpm0_fpd_aclk] [get_bd_pins ps/saxihp0_fpd_aclk] \
    [get_bd_pins resets/slowest_sync_clk] [get_bd_pins control/aclk] [get_bd_pins memory/aclk] \
    [get_bd_pins qwen3_gqa2_0/ap_clk] [get_bd_pins qwen3_w8_gemv_0/ap_clk]
connect_bd_net [get_bd_pins ps/pl_resetn0] [get_bd_pins resets/ext_reset_in]
connect_bd_net $rst [get_bd_pins control/aresetn] [get_bd_pins memory/aresetn] \
    [get_bd_pins qwen3_gqa2_0/ap_rst_n] [get_bd_pins qwen3_w8_gemv_0/ap_rst_n]
connect_bd_intf_net [get_bd_intf_pins ps/M_AXI_HPM0_FPD] [get_bd_intf_pins control/S00_AXI]
connect_bd_intf_net [get_bd_intf_pins control/M00_AXI] [get_bd_intf_pins qwen3_gqa2_0/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins control/M01_AXI] [get_bd_intf_pins qwen3_w8_gemv_0/s_axi_control]
connect_bd_intf_net [get_bd_intf_pins memory/M00_AXI] [get_bd_intf_pins ps/S_AXI_HP0_FPD]
set index 0
foreach source {
    qwen3_gqa2_0/m_axi_host_data qwen3_gqa2_0/m_axi_key_data
    qwen3_gqa2_0/m_axi_value_data qwen3_gqa2_0/m_axi_scale_data
    qwen3_w8_gemv_0/m_axi_host_data qwen3_w8_gemv_0/m_axi_weight_data
} {
    connect_bd_intf_net [get_bd_intf_pins $source] [get_bd_intf_pins [format "memory/S%02d_AXI" $index]]
    incr index
}
assign_bd_address
validate_bd_design
save_bd_design
set bd [get_files */qacc_system.bd]
generate_target all $bd
set wrapper [make_wrapper -files $bd -top]
add_files -norecurse $wrapper
set_property top qacc_system_wrapper [current_fileset]
if {[info exists ::env(ACCEL_BITSTREAM)] && $::env(ACCEL_BITSTREAM) eq "1"} {
    launch_runs impl_1 -to_step write_bitstream -jobs 2
    wait_on_run impl_1
    if {![string match "*Complete*" [get_property STATUS [get_runs impl_1]]]} {
        error "Implementation did not complete"
    }
    set bit [glob -nocomplain [file join $output qacc.runs impl_1 *.bit]]
    set hwh [glob -nocomplain [file join $output qacc.gen sources_1 bd qacc_system hw_handoff *.hwh]]
    if {[llength $bit] != 1 || [llength $hwh] != 1} {error "Expected one .bit/.hwh output"}
    file copy [lindex $bit 0] [file join $output qacc.bit]
    file copy [lindex $hwh 0] [file join $output qacc.hwh]
}
close_project
