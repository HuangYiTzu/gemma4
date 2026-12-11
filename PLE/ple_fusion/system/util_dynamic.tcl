# util_dynamic.tcl -- READ-ONLY: per-SLR utilization of the user (dynamic) region.
# The SLR totals in report_utilization -slr include sites the platform keeps for itself;
# kernels can only use the pblock_dynamic_SLR* areas, so this reports those pblocks.
# Usage:
#   vivado -mode batch -nojournal -log <log> -source util_dynamic.tcl -tclargs <routed.dcp> <new_out_dir>
# Output: <out>/util_<pblock>.rpt (one per pblock), <out>/pblocks.txt.  Never writes a dcp.
if {[llength $argv] != 2} { puts "ERROR: need <routed.dcp> <new_out_dir>"; exit 1 }
lassign $argv dcp out
if {![file exists $dcp]} { puts "ERROR: dcp not found: $dcp"; exit 1 }
if {[file exists $out]} { puts "ERROR: $out already exists, will not overwrite"; exit 1 }
file mkdir $out
open_checkpoint $dcp
set pbs [lsort [get_pblocks -quiet pblock_dynamic*]]
set fp [open "$out/pblocks.txt" w]
foreach p $pbs { puts $fp "$p  parent=[get_property PARENT $p]" }
close $fp
puts "UTIL-DYN: pblocks: $pbs"
if {[llength $pbs] == 0} { puts "UTIL-DYN: no pblock_dynamic* found"; exit 1 }
# report_utilization -pblocks takes only one pblock at a time
foreach p $pbs {
    report_utilization -pblocks $p -file "$out/util_$p.rpt"
    puts "UTIL-DYN: wrote util_$p.rpt [clock format [clock seconds] -format %H:%M]"
}
puts "UTIL-DYN: done [clock format [clock seconds] -format %H:%M] (no dcp written)"
exit 0
