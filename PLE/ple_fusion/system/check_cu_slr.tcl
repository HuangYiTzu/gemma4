# check_cu_slr.tcl -- READ-ONLY: where are the cells of one CU, per SLR (for v++ VPL-IMPL-100).
# Opens a routed dcp, counts the CU's placed primitive cells per SLR, and lists the cells
# outside the expected SLR with their type, clock region and worst setup slack through them.
# U280: clock region rows Y0-3 = SLR0, Y4-7 = SLR1, Y8-11 = SLR2.
# Usage:
#   vivado -mode batch -nojournal -log <log> -source check_cu_slr.tcl -tclargs <routed.dcp> <cu name> <expected SLR 0|1|2> <new_out_dir>
# Output: <out>/summary.txt.  Never writes a dcp.
if {[llength $argv] != 4} { puts "ERROR: need <routed.dcp> <cu> <slr> <new_out_dir>"; exit 1 }
lassign $argv dcp cu want out
if {![file exists $dcp]} { puts "ERROR: dcp not found: $dcp"; exit 1 }
if {[file exists $out]} { puts "ERROR: $out already exists, will not overwrite"; exit 1 }
file mkdir $out
set fp [open "$out/summary.txt" w]
proc P {s} { global fp; puts "CU-SLR: $s"; puts $fp $s; flush $fp }

P "check_cu_slr  [clock format [clock seconds] -format {%Y-%m-%d %H:%M}]  cu=$cu  expected SLR$want"
open_checkpoint $dcp
P "opened [clock format [clock seconds] -format %H:%M]"
set pat "level0_i/ulp/$cu/*"
set cnt [dict create 0 0 1 0 2 0]
set outside {}
foreach cr [get_clock_regions] {
    if {![regexp {X(\d+)Y(\d+)} [get_property NAME $cr] -> cx cy]} { continue }
    set s [expr {$cy / 4}]
    set cells [get_cells -quiet -of_objects [get_sites -quiet -of_objects $cr] -filter "NAME =~ $pat"]
    if {[llength $cells] == 0} { continue }
    dict incr cnt $s [llength $cells]
    if {$s != $want} { foreach c $cells { lappend outside [list $c [get_property NAME $cr] $s] } }
}
P "cells per SLR: SLR0 [dict get $cnt 0]  SLR1 [dict get $cnt 1]  SLR2 [dict get $cnt 2]"
P "outside SLR$want: [llength $outside]"
set n 0
foreach e $outside {
    if {[incr n] > 40} { P "  ... (only first 40 listed)"; break }
    lassign $e c cr s
    set ref [get_property REF_NAME $c]
    set p [get_timing_paths -quiet -setup -through [get_pins -quiet -of_objects $c] -max_paths 1 -nworst 1]
    set sl [expr {$p eq "" ? "-" : [get_property SLACK $p]}]
    set short [string range $c [string length "level0_i/ulp/$cu/"] end]
    P "  $ref  $cr (SLR$s)  slack $sl  $short"
}
P "done [clock format [clock seconds] -format %H:%M] (no dcp written)"
close $fp
exit 0
