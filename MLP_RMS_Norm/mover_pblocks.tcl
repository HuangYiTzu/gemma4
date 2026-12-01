# ===========================================================================
# mover_pblocks.tcl -- placement constraints for the MLP accelerator, run on
#                      the opened design just before place_design:
#
#   (A) the four mlp_mover compute units: spread EVENLY across the width of
#       SLR0, west of the platform's static shell, so that their SLR
#       crossings land on different SLL columns;
#   (B) mlp_engine_2: kept OFF the bottom clock-region row of SLR1, where the
#       crossings from SLR0 land.  (The same for mlp_engine_3 in SLR2 -- B' --
#       is implemented but SWITCHED OFF, see (B') below.)
#
# (The file kept its old name so the path in mlp_link.cfg did not change; it
# now places engines 2 and 3 as well.)
#
#   (C) at the very end it sources mlp_replicate.tcl from its own directory,
#       which marks a handful of high-fanout registers for the placer to
#       replicate.  Vivado allows only ONE pre-place hook per run, so that
#       script rides on this one.  See the header of mlp_replicate.tcl.
#
# Hooked in from mlp_link.cfg as
#     prop=run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=<abs path>/mover_pblocks.tcl
#
# Grep runme.log for "MLP-PBLOCK" to see what it actually did.  Anything it
# cannot find or compute is reported and SKIPPED: a missing pblock costs the
# experiment, not the build.
#
# The FIRST line it prints is MLP_PB_VERSION below, and the last one lists the
# engine pblocks really in effect.  Check both in runme.log within the first
# hour of a build: the eighth build ran a stale copy of this file (A3 still on)
# and nobody could tell until the reports came back.  Bump the version string
# whenever the file changes.
#
# ---------------------------------------------------------------------------
# (A) WHY THE MOVERS, AND WHY BY SLICE COLUMN NOW
#
# SLLs are handed out in 16 independent COLUMNS of 1440 per SLR boundary, and a
# crossing net can only use the columns near where it starts.  Each mover
# sends 4 x 512-bit lanes north (to engines 2 and 3), so where a mover sits
# decides which SLL columns those ~2,060 wires compete for.
#
# The platform's static shell (pblock_blp, util_pblock.rpt of the third
# Hardware build) is a strip in clock-region column X7 plus a sliver of X6 in
# all three SLRs, completely full (100 % CLB) and with ~10.8 k pre-routed SLLs
# of its own.  The dynamic region has CONTAIN_ROUTING=1, so our nets cannot
# borrow anything there.  The movers therefore stay in X0..X5.
#
# The third build split those six clock-region columns 1/2/1/2 -- the only
# way four movers fit six whole columns.  mover_3 got X3 alone, a column with
# many BRAM/URAM columns and few CLBs (41 k LUT sites against 111-121 k for
# the two-column movers): it filled 62 % of that column's CLBs and drove SLL
# column 7 to 169 % of capacity, the new hot spot of that build.
#
# (Since the ninth build a mover sends 2 x 512-bit lanes north -- one to
# engine 2, one to engine 3 -- i.e. ~1,030 wires instead of the 4 lanes /
# ~2,060 wires described above; kernel.h, FOUR LANES PER ENGINE.)
#
# The pblocks are now cut from SLICE columns instead of clock regions: the
# SLICE columns of X0..X5 in SLR0 are divided into four groups with the SAME
# number of columns, and each group gets the BRAM columns (RAMB36 / RAMB18)
# that sit between its first and last SLICE column.  Every mover gets ~1.5
# clock-region columns of CLBs -- about three SLL columns -- instead of one
# or two.  Full SLR0 height, as before.
#
# Only the four movers are constrained; engine 1, ctrl, collect and every
# platform block still use all of SLR0 (EXCLUDE_PLACEMENT stays false).
#
# ---------------------------------------------------------------------------
# (B) WHY ENGINE 2
#
# The SLR0 -> SLR1 SLLs land in Laguna tiles along the bottom of SLR1.  In the
# third build the placer put engine 2's MAC array right on top of them: the
# router's worst SLR1 window started at LAG_LAG_X4Y260 (the Laguna row) and
# was 68-76 % engine 2 kstep logic (congestion.rpt, "South Long" level 7).
# Everything that crosses into SLR1 -- engine 2's own 8 lanes, and engine 3's
# 8 lanes on their way on to SLR2 (4 + 4 since the ninth build) -- had to
# squeeze through that array.
#
# Engine 2 is therefore confined to the clock-region rows of SLR1 ABOVE the
# bottom one (MLP_ENG_PBLOCKS below), over columns X0..X6 (X7 is the static strip).
# The bottom row stays free for the landing traffic and the lane FIFOs.
#
# Capacity: the pblock keeps 3/4 of SLR1.  Engine 2 needs 1543 DSP and 128
# URAM; the script prints what the pblock offers and warns above 85 %.  The
# fourth build placed and routed it at 71.4 % DSP / 53.3 % URAM without trouble.
#
# (B') WHY ENGINE 3 TOO (added after the fourth Hardware build)
#
# That build routed but failed the write_bitstream timing check on the
# platform's PCIe clock dma_ip_axi_aclk_1 (-0.354 ns, not scalable).  Every
# failing path sits in platform IP at the BOTTOM of SLR2 (CLB rows 497..582,
# just above the SLR1/SLR2 boundary at 480): the SLR2 end of the host->HBM
# register slice (hmss_0/.../slice0_12, slr_master) and the host data
# SmartConnect (axi_data_sc).  Their one-flop-drives-500..1000-loads nets
# were spread over dozens of rows, in the same corner where the SLR1 -> SLR2
# SLLs land (columns 12-15 at 127-201 % demand) and where engine 3 and its
# incoming lanes were placed.
#
# Engine 3 gets the same treatment as engine 2: the clock-region rows of SLR2
# above the bottom one, columns X0..X6.  The bottom row is left to the SLL
# landing traffic, engine 3's lane FIFOs and that platform logic, which can
# then be placed compactly.  (The fanout itself is split by mlp_replicate.tcl;
# this pblock only makes room.)
#
# SWITCHED OFF AFTER THE SEVENTH BUILD (skip count 0 in MLP_ENG_PBLOCKS).
# The sixth and seventh builds -- the only two with this pblock -- both failed
# route_design, and both had the same, worse SLL demand than the fourth build
# (the only one that routed, and the only one without it):
#     SLR0-1 column 7    113 % (4th)  ->  160 % (6th) / 162 % (7th)
#     SLR0-1 column 11   112 %        ->  132 %       / 130 %
#     SLR1-2 column 11   112 %        ->  154 %       / 154 %
# The seventh build's 1,046 overlaps sat mostly in the centre of SLR0 right
# under SLL column 7 (vertical long wires queueing for the crossing), while
# its placement was otherwise identical to the sixth build's.  A pblock
# changes the placer's GLOBAL solution, not just the engine it constrains;
# this one moved the lane crossings onto columns that were already busy.
# Re-enable it (skip count 1) only together with a check of the SLL demand
# table ("Estimated SLL Demand Per Column" in runme.log).
#
# The EIGHTH build was supposed to be the first without it, but the build
# machine still ran the previous copy of this file (runme.log: "pb_mlp_engine_3
# -> ... bottom 1 row(s) left"), so it repeated the seventh build.  The NINTH
# build is the first one really without it; its runme.log must read
#     MLP-PBLOCK: mlp_engine_3: skip rows = 0, left unconstrained
#     MLP-PBLOCK: engine pblocks in effect: pb_mlp_engine_2
# (It also halves the weight lanes, so the SLL table will differ for that
# reason too.)
#
# If an engine pblock ever warns about capacity, set that engine's skip count
# to 0 in MLP_ENG_PBLOCKS (= the old free placement).
# ===========================================================================

set MLP_PB_VERSION "2026-09-29 (build 9: A3 off, 4 weight lanes per engine)"

set MLP_NMV      4
set MLP_MV_BASE  "mlp_mover"

# Clock-region columns the movers must NOT use (static strip, see (A)).  Set to
# {} to spread over every column.
set MLP_MV_EXCLUDE_COLS {6 7}

# Engines 2 and 3 (see (B) and (B')): one entry per engine,
#   { CU name   SLR   clock-region columns it may use   bottom rows to leave free }
# A skip count of 0 means no pblock for that engine (free placement).
# Engine 3 is 0: B' is off since the seventh build (see (B') above).
set MLP_ENG_PBLOCKS {
	{mlp_engine_2  SLR1  {0 1 2 3 4 5 6}  1}
	{mlp_engine_3  SLR2  {0 1 2 3 4 5 6}  0}
}
# what one engine needs (report_accelerator_utilization of the fourth build)
set MLP_ENG_NEED_DSP  1543
set MLP_ENG_NEED_URAM 128

puts "MLP-PBLOCK: ==================================================="
puts "MLP-PBLOCK: mover_pblocks.tcl version $MLP_PB_VERSION"

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

# Locate a compute unit by instance name.  Vitis puts it at level0_i/ulp/<cu>;
# try the qualified pattern first and fall back to a bare match, and take the
# shortest name (the CU wrapper, not something inside it).
proc mlp_find_cu {name} {
	foreach pat [list "*/$name" "*$name"] {
		set hits [get_cells -quiet -hierarchical -filter "NAME =~ $pat"]
		if {[llength $hits] == 0} { continue }
		set best ""
		foreach c $hits {
			if {$best eq "" || [string length $c] < [string length $best]} {
				set best $c
			}
		}
		return $best
	}
	return ""
}

# X / Y index out of a site or clock-region name ("SLICE_X12Y34", "X3Y7")
proc mlp_xy {name xv yv} {
	upvar 1 $xv x
	upvar 1 $yv y
	if {[regexp {X([0-9]+)Y([0-9]+)$} $name -> x y]} {
		scan $x %d x
		scan $y %d y
		return 1
	}
	return 0
}

# the clock regions of an SLR, as {column row name} triples
proc mlp_slr_grid {slr_name} {
	set out {}
	set slr [get_slrs -quiet $slr_name]
	if {[llength $slr] == 0} { return $out }
	foreach cr [get_clock_regions -quiet -of_objects $slr] {
		if {[mlp_xy [get_property NAME $cr] cx cy]} {
			lappend out [list $cx $cy $cr]
		}
	}
	return $out
}

# Replace (or create) a pblock holding exactly one cell.  Both properties
# below are already the Vivado defaults; they are set so the intent is on the
# record (a placement constraint only; other logic may still use the sites),
# inside catch because a renamed property must not abort place_design.
proc mlp_new_pblock {pb cell} {
	if {[llength [get_pblocks -quiet $pb]] > 0} {
		delete_pblocks $pb
	}
	create_pblock $pb
	add_cells_to_pblock $pb $cell
	if {[catch {
		set_property CONTAIN_ROUTING   false [get_pblocks $pb]
		set_property EXCLUDE_PLACEMENT false [get_pblocks $pb]
	} msg]} {
		puts "MLP-PBLOCK: note - could not set pblock properties on $pb ($msg)"
	}
}

# Min / max X and Y of the sites in a list, as a site range
# "<prefix>X<x0>Y<y0>:<prefix>X<x1>Y<y1>", or "" if the list is empty.
proc mlp_site_range {prefix sites} {
	set x0 ""; set x1 ""; set y0 ""; set y1 ""
	foreach s $sites {
		if {![mlp_xy $s x y]} { continue }
		if {$x0 eq "" || $x < $x0} { set x0 $x }
		if {$x1 eq "" || $x > $x1} { set x1 $x }
		if {$y0 eq "" || $y < $y0} { set y0 $y }
		if {$y1 eq "" || $y > $y1} { set y1 $y }
	}
	if {$x0 eq ""} { return "" }
	return "${prefix}X${x0}Y${y0}:${prefix}X${x1}Y${y1}"
}

# ===========================================================================
# (A) the four movers, SLICE-column split of SLR0's usable columns
# ===========================================================================
proc mlp_place_movers {} {
	global MLP_NMV MLP_MV_BASE MLP_MV_EXCLUDE_COLS

	set grid [mlp_slr_grid SLR0]
	if {[llength $grid] == 0} {
		puts "MLP-PBLOCK: ERROR - cannot enumerate SLR0's clock regions, movers not placed"
		return
	}

	set crs {}
	set cols {}
	foreach g $grid {
		lassign $g cx cy cr
		if {[lsearch -exact -integer $MLP_MV_EXCLUDE_COLS $cx] < 0} {
			lappend crs $cr
			lappend cols $cx
		}
	}
	set cols [lsort -integer -unique $cols]
	puts "MLP-PBLOCK: movers: SLR0 clock-region columns X[join $cols ,X] (excluded {$MLP_MV_EXCLUDE_COLS})"

	# every SLICE of those clock regions, with its column index and RPM_X
	# (RPM_X is the device-wide horizontal position, comparable across site
	# types, which is what lets the BRAM columns be assigned to a group)
	set slices [get_sites -quiet -of_objects $crs -filter {NAME =~ SLICE_*}]
	if {[llength $slices] == 0} {
		puts "MLP-PBLOCK: ERROR - no SLICE sites found, movers not placed"
		return
	}
	set rpms [get_property RPM_X $slices]
	array set col_rpm {}
	array set col_n   {}
	foreach s $slices r $rpms {
		if {![mlp_xy $s x y]} { continue }
		if {![info exists col_rpm($x)] || $r < $col_rpm($x)} { set col_rpm($x) $r }
		incr col_n($x)
	}
	set xs [lsort -integer [array names col_rpm]]
	set nx [llength $xs]
	if {$nx < $MLP_NMV} {
		puts "MLP-PBLOCK: ERROR - only $nx SLICE columns, movers not placed"
		return
	}

	# the four groups: equal numbers of SLICE columns, west to east (mover j
	# owns HBM[8j-8 .. 8j-1], and the HBM stack's ports run west to east too)
	set g_x0 {}; set g_x1 {}; set g_rpm0 {}
	for {set j 0} {$j < $MLP_NMV} {incr j} {
		set i0 [expr {($j * $nx) / $MLP_NMV}]
		set i1 [expr {(($j + 1) * $nx) / $MLP_NMV - 1}]
		lappend g_x0   [lindex $xs $i0]
		lappend g_x1   [lindex $xs $i1]
		lappend g_rpm0 $col_rpm([lindex $xs $i0])
	}

	# which group an RPM_X belongs to: the last group starting at or before it
	proc mlp_group_of {rpm starts} {
		set g 0
		for {set j 0} {$j < [llength $starts]} {incr j} {
			if {$rpm >= [lindex $starts $j]} { set g $j }
		}
		return $g
	}

	# split the SLICEs, RAMB36s and RAMB18s of the usable regions by group
	for {set j 0} {$j < $MLP_NMV} {incr j} {
		set grp_sl($j) {}; set grp_b36($j) {}; set grp_b18($j) {}
	}
	foreach s $slices r $rpms {
		lappend grp_sl([mlp_group_of $r $g_rpm0]) $s
	}
	foreach {kind pat} {b36 RAMB36_* b18 RAMB18_*} {
		set bs [get_sites -quiet -of_objects $crs -filter "NAME =~ $pat"]
		if {[llength $bs] == 0} { continue }
		foreach b $bs r [get_property RPM_X $bs] {
			lappend grp_${kind}([mlp_group_of $r $g_rpm0]) $b
		}
	}

	set n_done 0
	for {set j 0} {$j < $MLP_NMV} {incr j} {
		set cu_name "${MLP_MV_BASE}_[expr {$j + 1}]"
		set cell    [mlp_find_cu $cu_name]
		if {$cell eq ""} {
			puts "MLP-PBLOCK: WARNING - compute unit '$cu_name' not found, SKIPPED."
			puts "MLP-PBLOCK:           Check the CU names in mlp_link.cfg."
			continue
		}

		set ranges {}
		foreach {prefix lst} [list SLICE_ $grp_sl($j) RAMB36_ $grp_b36($j) RAMB18_ $grp_b18($j)] {
			set r [mlp_site_range $prefix $lst]
			if {$r ne ""} { lappend ranges $r }
		}
		if {[llength $ranges] == 0} {
			puts "MLP-PBLOCK: WARNING - empty site group for $cu_name, SKIPPED."
			continue
		}

		set pb "pb_${cu_name}"
		mlp_new_pblock $pb $cell
		resize_pblock $pb -add $ranges

		puts [format "MLP-PBLOCK: %-16s SLICE columns X%d..X%d  (%d SLICE, %d RAMB36)  %s  (%s)" \
		      $pb [lindex $g_x0 $j] [lindex $g_x1 $j] \
		      [llength $grp_sl($j)] [llength $grp_b36($j)] [join $ranges { }] $cell]
		incr n_done
	}

	puts "MLP-PBLOCK: $n_done of $MLP_NMV mover pblocks created"
	if {$n_done != $MLP_NMV} {
		puts "MLP-PBLOCK: WARNING - the mover spread is INCOMPLETE; expect the SLL"
		puts "MLP-PBLOCK:           column demand to stay lopsided."
	}
}

# ===========================================================================
# (B) / (B') one engine above the bottom clock-region row(s) of its SLR
# ===========================================================================
proc mlp_place_engine {cu_name slr_name cols skip_rows} {
	global MLP_ENG_NEED_DSP MLP_ENG_NEED_URAM

	if {$skip_rows <= 0} {
		# "off" means off: also drop a pblock of that name if the design
		# already carries one (e.g. from an opened checkpoint)
		set pb "pb_${cu_name}"
		if {[llength [get_pblocks -quiet $pb]] > 0} {
			delete_pblocks $pb
			puts "MLP-PBLOCK: $cu_name: removed the existing pblock $pb"
		}
		puts "MLP-PBLOCK: $cu_name: skip rows = 0, left unconstrained"
		return
	}
	set cell [mlp_find_cu $cu_name]
	if {$cell eq ""} {
		puts "MLP-PBLOCK: WARNING - compute unit '$cu_name' not found, SKIPPED."
		return
	}

	set grid [mlp_slr_grid $slr_name]
	set rows {}
	foreach g $grid { lappend rows [lindex $g 1] }
	set rows [lsort -integer -unique $rows]
	if {[llength $rows] <= $skip_rows} {
		puts "MLP-PBLOCK: WARNING - $slr_name has only [llength $rows] clock-region rows, $cu_name SKIPPED."
		return
	}
	set keep [lrange $rows $skip_rows end]
	set r0 [lindex $keep 0]
	set r1 [lindex $keep end]

	set crs {}
	set ranges {}
	foreach c [lsort -integer -unique $cols] {
		set col_crs {}
		foreach g $grid {
			lassign $g cx cy cr
			if {$cx == $c && $cy >= $r0 && $cy <= $r1} { lappend col_crs $cr }
		}
		if {[llength $col_crs] == 0} { continue }
		set crs [concat $crs $col_crs]
		lappend ranges "CLOCKREGION_X${c}Y${r0}:CLOCKREGION_X${c}Y${r1}"
	}
	if {[llength $ranges] == 0} {
		puts "MLP-PBLOCK: WARNING - no clock regions for $cu_name, SKIPPED."
		return
	}

	# what the pblock offers.  The static strip's sites inside X6 are counted
	# too (the dynamic region cannot use them), so the true headroom is a
	# little smaller than printed.
	set n_dsp  [llength [get_sites -quiet -of_objects $crs -filter {NAME =~ DSP48E2_*}]]
	set n_uram [llength [get_sites -quiet -of_objects $crs -filter {NAME =~ URAM288_*}]]
	set pb "pb_${cu_name}"
	mlp_new_pblock $pb $cell
	resize_pblock $pb -add $ranges
	puts "MLP-PBLOCK: $pb -> [join $ranges { }]  ($cell)"
	puts "MLP-PBLOCK:   rows Y${r0}..Y${r1} of $slr_name (bottom $skip_rows row(s) left to the SLL landing zone)"
	foreach {what have need} [list DSP $n_dsp $MLP_ENG_NEED_DSP URAM $n_uram $MLP_ENG_NEED_URAM] {
		if {$have == 0} {
			puts "MLP-PBLOCK:   $what sites: could not count"
			continue
		}
		set pct [expr {100.0 * $need / $have}]
		puts [format "MLP-PBLOCK:   %-4s %5d needed / %5d sites = %5.1f %%" $what $need $have $pct]
		if {$pct > 85.0} {
			puts "MLP-PBLOCK:   WARNING - $cu_name fills its pblock's $what above 85 %;"
			puts "MLP-PBLOCK:             set its skip count to 0 if placement struggles."
		}
	}
}

# ---------------------------------------------------------------------------
# For the record: where does this platform's static shell actually sit?  Only
# printed, never used.  Wrapped in catch because the query form is not
# guaranteed across releases.
# ---------------------------------------------------------------------------
foreach spb [get_pblocks -quiet pblock_blp_slr*] {
	if {![catch {get_clock_regions -quiet -of_objects $spb} scrs] && [llength $scrs] > 0} {
		puts "MLP-PBLOCK: static shell $spb covers [lsort $scrs]"
	}
}

# Each part runs in its own catch: an unexpected Tcl error in one of them
# must not abort place_design after hours of synthesis, nor stop the other.
if {[catch {mlp_place_movers} msg]} {
	puts "MLP-PBLOCK: ERROR in mlp_place_movers: $msg -- that part was SKIPPED"
}
foreach e $MLP_ENG_PBLOCKS {
	lassign $e cu slr cols skip
	if {[catch {mlp_place_engine $cu $slr $cols $skip} msg]} {
		puts "MLP-PBLOCK: ERROR placing $cu: $msg -- that part was SKIPPED"
	}
}
# one line that says what is really constrained (not what was intended)
set mlp_eng_pbs [lsort [get_pblocks -quiet pb_mlp_engine_*]]
if {[llength $mlp_eng_pbs] == 0} { set mlp_eng_pbs "(none)" }
puts "MLP-PBLOCK: engine pblocks in effect: [join $mlp_eng_pbs { }]"
puts "MLP-PBLOCK: ==================================================="

# ---------------------------------------------------------------------------
# (C) fix A1: the pre-place replication marks (mlp_replicate.tcl, same
# directory as this file).  A missing file is reported, not fatal.
# ---------------------------------------------------------------------------
set mlp_rep_script [file join [file dirname [file normalize [info script]]] mlp_replicate.tcl]
if {[file exists $mlp_rep_script]} {
	if {[catch {source $mlp_rep_script} msg]} {
		puts "MLP-REPL: ERROR sourcing $mlp_rep_script: $msg -- skipped"
	}
} else {
	puts "MLP-REPL: WARNING - $mlp_rep_script not found, no replication marks set"
}
