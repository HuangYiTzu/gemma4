# rmsnorm_hls_pre.tcl -- HLS pre-synthesis Tcl for the two RMSNorm kernels of
#                        package mlp_norm_20261111
#                        (pre_feedforward_layernorm_hls, post_feedforward_
#                        layernorm_hls).  Sourced by v++ -c through
#                        rmsnorm_compile.cfg (hls.pre_tcl).
#
# The kernels are placed in SLR1 (mlp_link.cfg) but their global memory is
# PLRAM[0] / PLRAM[1] in SLR0, so their single m_axi bundle (gmemS) crosses
# the SLR0/SLR1 boundary.  The Vitis flow widens m_axi ports to 512 bit by
# default; a 512-bit AXI master costs on the order of 1,200 SLLs (512 read
# data + 512 write data + 64 strobes + address / control), for 6 KB per token.
# 64 bit carries that at 8 B/cycle -- the kernels consume 4 B/cycle (one
# 26/32-bit element per II=1 iteration) -- for a few hundred SLLs.
#
# This only changes the bus width; the memory layout of the arrays (4 B per
# ap_int<26>/<32>/<24> element, 1 B per ap_int<8>) and the results do not
# change.  The package sources themselves stay untouched.
#
# CHECK in the kernel's csynth report (v++ -c ... _x/<kernel>/.../csynth.rpt,
# "M_AXI" table): m_axi_gmemS data width 64.

config_interface -m_axi_max_widen_bitwidth 64
puts "rmsnorm_hls_pre.tcl: m_axi_max_widen_bitwidth = 64 (SLR1 kernel, PLRAM in SLR0)"
