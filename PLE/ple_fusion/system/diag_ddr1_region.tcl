# diag_ddr1_region.tcl -- READ-ONLY diagnosis of a routed merged design (v4).
# Opens the dcp, writes text reports into a NEW folder, never writes a dcp.
# Usage:
#   vivado -mode batch -nojournal -log <log> -source diag_ddr1_region.tcl -tclargs <routed.dcp> <new_out_dir>
# Output (<out>/):
#   summary.txt     failing mmcm_clkout0 endpoints / startpoints per clock region,
#                   DDR[1] controller (ddr4_mem01) sites per clock region,
#                   cell owners (kernel CU / platform block) in the hot clock regions
#   timing_mmcm_top20.rpt, congestion.rpt (if available), util_slr.rpt
# puts uses ASCII only (Vivado Tcl console garbles non-ASCII).

if {[llength $argv] != 2} { puts "ERROR: need <routed.dcp> <new_out_dir>"; exit 1 }
set dcp [lindex $argv 0]
set out [lindex $argv 1]
if {![file exists $dcp]} { puts "ERROR: dcp not found: $dcp"; exit 1 }
if {[file exists $out]} { puts "ERROR: $out already exists, will not overwrite"; exit 1 }
file mkdir $out
set fp [open "$out/summary.txt" w]
proc P {s} { global fp; puts $s; puts $fp $s; flush $fp }
proc dict2pairs {d} { set r {}; dict for {k v} $d { lappend r [list $k $v] }; return [lsort -integer -decreasing -index 1 $r] }
proc count {lst} { set d [dict create]; foreach x $lst { dict incr d $x }; return [dict2pairs $d] }
proc owner {c} {
    set p [split $c /]
    if {[lindex $p 2] eq "memory_subsystem"} { return [join [lrange $p 0 5] /] }
    return [join [lrange $p 0 2] /]
}

P "== diag_ddr1_region  [clock format [clock seconds] -format {%Y-%m-%d %H:%M}]"
P "dcp: $dcp"
open_checkpoint $dcp
P "opened  [clock format [clock seconds] -format %H:%M]"

# ---- 1. failing mmcm_clkout0 paths ----------------------------------------
set paths [get_timing_paths -quiet -setup -group mmcm_clkout0 -max_paths 6000 -nworst 1 -slack_lesser_than 0]
P ""
P "== 1. failing mmcm_clkout0 setup paths: [llength $paths] (report said 4141 endpoints)"
if {[llength $paths]} {
    set ec [get_cells -quiet -of_objects [get_pins -quiet [get_property ENDPOINT_PIN $paths]]]
    set sc [get_cells -quiet -of_objects [get_pins -quiet [get_property STARTPOINT_PIN $paths]]]
    P "-- endpoint cells per clock region (cell count):"
    foreach kv [count [get_property CLOCK_REGION [get_sites -quiet -of_objects $ec]]] { P "   [lindex $kv 0]  [lindex $kv 1]" }
    P "-- startpoint cells per clock region:"
    foreach kv [count [get_property CLOCK_REGION [get_sites -quiet -of_objects $sc]]] { P "   [lindex $kv 0]  [lindex $kv 1]" }
    P "-- endpoint owner (top 15):"
    set ol {}; foreach c $ec { lappend ol [owner $c] }
    foreach kv [lrange [count $ol] 0 14] { P "   [lindex $kv 1]  [lindex $kv 0]" }
    P "-- endpoint sub-block inside ddr4_mem01 (top 10):"
    set sl {}
    foreach c $ec { set p [split $c /]; lappend sl [join [lrange $p 6 9] /] }
    foreach kv [lrange [count $sl] 0 9] { P "   [lindex $kv 1]  [lindex $kv 0]" }
    report_timing -group mmcm_clkout0 -max_paths 20 -nworst 1 -setup -file "$out/timing_mmcm_top20.rpt"
}

# ---- 2. where the DDR[1] controller sits ------------------------------------
set mig [get_cells -quiet -hierarchical -filter {IS_PRIMITIVE && NAME =~ "level0_i/ulp/memory_subsystem/inst/memory/ddr4_mem01/*"}]
P ""
P "== 2. ddr4_mem01 primitive cells: [llength $mig]"
set migsites [get_sites -quiet -of_objects $mig]
set migreg [count [get_property CLOCK_REGION $migsites]]
foreach kv $migreg { P "   [lindex $kv 0]  [lindex $kv 1] sites" }

# ---- 3. who occupies the hot clock regions ----------------------------------
set hot {}
foreach kv [lrange $migreg 0 3] { lappend hot [lindex $kv 0] }
if {[llength $paths]} {
    foreach kv [lrange [count [get_property CLOCK_REGION [get_sites -quiet -of_objects $ec]]] 0 3] {
        if {[lsearch $hot [lindex $kv 0]] < 0} { lappend hot [lindex $kv 0] }
    }
}
P ""
P "== 3. cell owners in hot clock regions: $hot"
foreach r $hot {
    set cr [get_clock_regions -quiet $r]
    if {$cr eq ""} { continue }
    set cells [get_cells -quiet -of_objects [get_sites -quiet -of_objects $cr]]
    set ol {}; foreach c $cells { lappend ol [owner $c] }
    P "-- $r : [llength $cells] cells (top 15 owners)"
    foreach kv [lrange [count $ol] 0 14] { P "   [lindex $kv 1]  [lindex $kv 0]" }
}

# ---- 4. extra reports -------------------------------------------------------
if {[catch {report_design_analysis -congestion -file "$out/congestion.rpt"} e]} { P "congestion report not available: $e" }
catch {report_utilization -slr -file "$out/util_slr.rpt"}
P ""
P "== done  [clock format [clock seconds] -format %H:%M]  (no dcp written)"
close $fp
exit 0
