/*******************************************************************************
** HOST code for the Gemma-4-E2B MLP accelerator (Alveo U280, Vitis / OpenCL)
**
**   o) detects the Xilinx platform / target device, loads the xclbin
**   o) loads the real INT2 QAT weights and scales of layer 15 from the
**      bin_packing_mlp.py export (mlp_bin_output/layer_15; format at the top
**      of mlp_model.h).  The export already has the HBM layout:
**        - W_gate / W_up : fused column zip, ^0xAA, 512-column macro tiles,
**                          SLR(t) = t/16, 16 columns per pseudo-channel
**        - W_down        : K split, SLR(n_tile,k_tile) = k_tile/8,
**                          4 rows per pseudo-channel
**      so gate_up_weight_pcNN.bin ++ down_weight_slr{0,1,2}_pcNN.bin is
**      channel image NN in region layout.  Before the upload every image is
**      re-ordered into the HBM UPLOAD ORDER (beat 3*a + s, kernel.h) with
**      mlp_interleave_for_mover(), so the movers read it sequentially, and
**      the 32 images are then transposed word by word inside every address
**      with mlp_shuffle_for_intake(), the order the engine's intake writes.
**   o) derives the per-channel requant multipliers r_g / r_u from the
**      checkpoint's weight and activation scales
**   o) pins every channel image to its own HBM bank (XCL_MEM_TOPOLOGY), which
**      is what lets the SLR0 data movers own all 32 AXI ports locally
**   o) runs the MLP between the two RMSNorm kernels of package
**      mlp_norm_20261111 and checks every stage bit-exactly:
**
**        acc1 -> pre_feedforward_layernorm_hls -> x_q      (PLRAM[0])
**             -> MLP (ctrl, movers, engines, collect) -> p  (PLRAM[1])
**             -> post_feedforward_layernorm_hls -> delta24  (PLRAM[1])
**
** REFERENCE ("method A", rms_ref.h): mlp_golden for x_q -> p, and the RMSNorm
** package's own HLS C++ functions, compiled for the CPU, for the two RMSNorm
** stages.  pre_ffn is also checked against the Python golden's expected codes
** stored in pfn_vectors.bin.
**
** TEST CASES.  x_q cases (mlp_gen_x, MLP_TC_*): the host writes x_q directly
** and pre_ffn is not launched -- the MLP's own corner cases.  Chain cases: a
** real acc1 vector of this layer from pfn_vectors.bin (pre_ffn/tb_data of the
** package) goes through all three stages.
**
** The accelerator is ELEVEN compute units (mlp_link.cfg):
**     ctrl_1     (mlp_ctrl,    SLR0)      x_q (packed INT8) / r_g / r_u
**                                         -> 3 control lanes
**     mover_1..4 (mlp_mover,   SLR0)      8 HBM ports each; CU j owns
**                                         HBM[8j..8j+7] and engine lane j
**     eng_1/2/3  (mlp_engine,  SLR0/1/2)  one MAC array per SLR, FREE-RUNNING
**     collect_1  (mlp_collect, SLR0)      raw INT32 MAC p
**     pre_feedforward_layernorm_hls_1   (SLR1)  acc1 -> x_q
**     post_feedforward_layernorm_hls_1  (SLR1)  p -> delta24
** The engines have stream ports only (ap_ctrl_none) and are started by the
** data that the control kernel and the movers push, so the host never
** touches them; the other eight are enqueued per case.
**
** WHY FOUR MOVERS.  One 32-port mover made every SLR-crossing net start from
** the same block, and SLLs are allocated per column: route_design measured
** 207 % demand on one column against 14 % on another and refused the design
** (VPL 35-3, global congestion level 7) although the boundary total was only
** 83 %.  Four CUs anchored to four contiguous HBM blocks start their crossings
** from four points across the die width.  See kernel.h for the full argument.
** Nothing about the DATA changed -- the weight files and their HBM banks are
** exactly as before, only which CU reads which bank.
**
** The four movers are four CUs of ONE kernel, so they are selected by CU name:
**     clCreateKernel(program, "mlp_mover:{mlp_mover_1}", ...)
**
** The v++ link must place the ports on matching banks, e.g.
**     [connectivity]
**     sp=mlp_mover_1.w_hbm_0:HBM[0]  ... sp=mlp_mover_1.w_hbm_7:HBM[7]
**     sp=mlp_mover_2.w_hbm_0:HBM[8]  ... and so on to mlp_mover_4 / HBM[31]
**     sp=mlp_ctrl_1.x_q:PLRAM[0]      (x_q / r_g / r_u = gmemS bundle)
**     sp=pre_feedforward_layernorm_hls_1.acc1_in:PLRAM[0]   (+ .y_out = x_q)
**     sp=mlp_collect_1.p_out:PLRAM[1]
**     sp=post_feedforward_layernorm_hls_1.down_proj_mac_out:PLRAM[1] (+ .y_out)
**                                 NOT on HBM -- hmss_0 has only 33 slots;
**                                 NOT on DDR[0] -- that instantiates a whole
**                                 DDR4 controller in the busiest SLR
**     slr=mlp_engine_2:SLR1
** The control-plane buffers below are created WITHOUT a bank flag on
** purpose: XRT allocates each one in whatever bank its kernel argument is
** connected to, so moving them between DDR / PLRAM is a link-only change.
** x_q and p are each SHARED by two kernels (pre_ffn -> mlp_ctrl, mlp_collect
** -> post_ffn); that only works because both ports of each pair sit on the
** same bank (PLRAM[0] / PLRAM[1]) -- XRT refuses a buffer whose arguments
** live in different banks.
**
** Based on the Xilinx 2018 OpenCL host template.
*******************************************************************************/

#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdlib.h>
#include <stdio.h>
#include <cstring>
#include <cmath>
#include <iostream>
#include <string>
#include <fstream>
#include <iomanip>

using namespace std;

#include <CL/cl.h>
#include <CL/cl_ext.h>

#include "help_functions.h"

#define MLP_HOST_ONLY          // plain C++ view of kernel.h (no ap_fixed)
#include "kernel.h"
#include "mlp_model.h"
#include "rms_ref.h"           // method A: the RMSNorm package's C++ as reference

#define ALL_MESSAGES

#ifndef XCL_MEM_TOPOLOGY
#define XCL_MEM_TOPOLOGY (1 << 31)
#endif

// ---------------------------------------------------------------------------
// Pass/fail: every stage from acc1 to delta24 is integer arithmetic, so the
// reference chain predicts x_q, p and delta24 EXACTLY.  Any nonzero
// difference is a real error (layout, DSP split, transfer, hand-over, ...).
// ---------------------------------------------------------------------------

// kernel arguments: a mover CU takes its MLP_NPC_MV HBM channels, the control
// kernel takes x_q / r_g / r_u, the collector p, the two RMSNorm kernels
// (in, layer_idx, out).  The three engines have none (stream ports only).
#define MLP_NB_ARGS_MOVER   MLP_NPC_MV
#define MLP_NB_ARGS_CTRL    3
#define MLP_NB_ARGS_COLLECT 1
#define MLP_NB_ARGS_RMS     3

// enqueued kernels per test case: the collector, the control kernel, pre_ffn
// (chain cases only), post_ffn and the MLP_NMV movers.  Their events sit at
// K_exe_event[c * MLP_KPC + ...] in the order below.
#define MLP_KPC             (4 + MLP_NMV)
#define MLP_KEV_COLLECT(c)  ((c) * MLP_KPC + 0)
#define MLP_KEV_CTRL(c)     ((c) * MLP_KPC + 1)
#define MLP_KEV_PRE(c)      ((c) * MLP_KPC + 2)
#define MLP_KEV_POST(c)     ((c) * MLP_KPC + 3)
#define MLP_KEV_MOVER(c, j) ((c) * MLP_KPC + 4 + (j))

static void *aligned_alloc_or_die(size_t bytes, const char *what)
{
	void *ptr = nullptr;
	if (posix_memalign(&ptr, 4096, bytes)) {
		cout << endl << "HOST-Error: Out of Memory allocating " << what
		     << " (" << bytes << " B)" << endl << endl;
		exit(EXIT_FAILURE);
	}
	return ptr;
}

// ********************************************************************************** //
// ---------------------------------------------------------------------------------- //
//                          M A I N    F U N C T I O N                                 //
// ---------------------------------------------------------------------------------- //
// ********************************************************************************** //

int main(int argc, char* argv[])
{
	cout << endl;

	// ============================================================================
	// Step 1: Check Command Line Arguments
	// ============================================================================
	#ifdef ALL_MESSAGES
	cout << "HOST-Info: ============================================================= " << endl;
	cout << "HOST-Info: (Step 1) Check Command Line Arguments                      " << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	#endif

	if (argc < 4 || argc > 8)
	{
		cout << "HOST-Error: Incorrect command line syntax " << endl;
		cout << "HOST-Info:  Usage: " << argv[0] << " <Platform_Vendor> <Device_Name> <XCLBIN_File>"
		     << " [Nb_Of_XQ_Cases] [Layer_Dir] [Nb_Of_Chain_Cases] [PFN_Vectors_File]" << endl;
		cout << "HOST-Info:    Nb_Of_XQ_Cases    : x_q cases, pre_ffn skipped (default " << MLP_NB_TESTS << ")" << endl;
		cout << "HOST-Info:    Nb_Of_Chain_Cases : real acc1 cases through pre_ffn -> MLP -> post_ffn"
		     << " (default -1 = every case of the layer, 0 = none)" << endl << endl;
		return EXIT_FAILURE;
	}

	const char* Target_Platform_Vendor   = argv[1];
	const char* Target_Device_Name       = argv[2];
	const char* xclbinFilename           = argv[3];

	// An x_q case = one activation vector x_q (mlp_model.h, MLP_TC_*) written
	// straight into the x_q buffer; a chain case = one real acc1 vector that
	// pre_ffn turns into x_q.  The weights and scales are NOT part of a case:
	// they come from the checkpoint and stay resident in HBM, exactly as at
	// decode time where only the activation changes per token.  sw_emu is
	// slow, so both counts are settable from the command line.
	const int NB_XQ = (argc >= 5) ? atoi(argv[4]) : MLP_NB_TESTS;
	if (NB_XQ < 0) {
		cout << "HOST-Error: Nb_Of_XQ_Cases must be >= 0" << endl << endl;
		return EXIT_FAILURE;
	}
	char layer_dirbuf[1024];
	const char *layer_dir = (argc >= 6) ? argv[5]
	                      : mlp_find_layer_dir(layer_dirbuf, sizeof layer_dirbuf);
	const int NB_CHAIN_REQ = (argc >= 7) ? atoi(argv[6]) : -1;
	char pfn_buf[1024];
	const char *pfn_file = (argc >= 8) ? argv[7] : rms_find_pfn_vectors(pfn_buf, sizeof pfn_buf);

	// the chain cases: real acc1 vectors of this layer (the package's own
	// pre_ffn test vectors, Python-golden output included)
	rms_pfn_case_t *chain = 0;
	int NB_CHAIN = 0;
	if (NB_CHAIN_REQ != 0) {
		NB_CHAIN = rms_load_pfn_cases(pfn_file, MLP_LAYER_IDX, NB_CHAIN_REQ, &chain);
		if (NB_CHAIN <= 0) {
			cout << "HOST-Error: no layer-" << MLP_LAYER_IDX << " case in " << pfn_file
			     << " (pass Nb_Of_Chain_Cases = 0 to run without pre_ffn)" << endl << endl;
			return EXIT_FAILURE;
		}
	}
	const int NB_CASES = NB_XQ + NB_CHAIN;
	if (NB_CASES < 1) {
		cout << "HOST-Error: no test case to run" << endl << endl;
		return EXIT_FAILURE;
	}
	// case c is an x_q case for c < NB_XQ, else chain case c - NB_XQ
	#define IS_CHAIN(c)   ((c) >= NB_XQ)
	#define CHAIN_OF(c)   (&chain[(c) - NB_XQ])
	#define CASE_NAME(c)  (IS_CHAIN(c) ? rms_pfn_kind_name(CHAIN_OF(c)->kind) : mlp_case_name(c))

	cout << "HOST-Info: Platform_Vendor   : " << Target_Platform_Vendor << endl;
	cout << "HOST-Info: Device_Name       : " << Target_Device_Name << endl;
	cout << "HOST-Info: XCLBIN_file       : " << xclbinFilename << endl;
	cout << "HOST-Info: Model             : Gemma-4-E2B MLP layer " << MLP_LAYER_IDX
	     << ", K=" << MLP_K << " F=" << MLP_F << ", INT2 weights, decode stage" << endl;
	cout << "HOST-Info: Datapath          : pre_feedforward_layernorm -> MLP -> post_feedforward_layernorm" << endl;
	cout << "HOST-Info: Layer export      : " << layer_dir << endl;
	cout << "HOST-Info: acc1 vectors      : " << (NB_CHAIN ? pfn_file : "(none)") << endl;
	cout << "HOST-Info: Test cases        : " << NB_XQ << " x_q + " << NB_CHAIN
	     << " chain (weights loaded once, activations refreshed per case)" << endl;

	// ============================================================================
	// Step 2: Detect Target Platform and Target Device in a system.
	//         Create Context and Command Queue.
	// ============================================================================
	cout << endl;
	#ifdef ALL_MESSAGES
	cout << "HOST-Info: ============================================================= " << endl;
	cout << "HOST-Info: (Step 2) Detect Target Platform and Target Device in a system " << endl;
	cout << "HOST-Info:          Create Context and Command Queue                     " << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	#endif

	cl_uint         ui;

	cl_platform_id      *Platform_IDs;
	cl_uint             Nb_Of_Platforms;
	cl_platform_id      Target_Platform_ID;
	bool                Platform_Detected;
	char                *platform_info;

	cl_device_id        *Device_IDs;
	cl_uint             Nb_Of_Devices;
	cl_device_id        Target_Device_ID;
	bool                Device_Detected;
	char                *device_info;

	cl_context          Context;
	cl_command_queue    Command_Queue;

	cl_int              errCode;
	size_t              size;

	// ------------------------------------------------------------------------------------
	// Step 2.1: Get All PLATFORMS, then search for Target_Platform_Vendor (CL_PLATFORM_VENDOR)
	// ------------------------------------------------------------------------------------
	errCode = clGetPlatformIDs(0, NULL, &Nb_Of_Platforms);
	if (errCode != CL_SUCCESS || Nb_Of_Platforms <= 0) {
		cout << endl << "HOST-Error: Failed to get the number of available platforms" << endl << endl;
		return EXIT_FAILURE;
	}

	#ifdef ALL_MESSAGES
	cout << "HOST-Info: Number of detected platforms : " << Nb_Of_Platforms << endl;
	#endif

	Platform_IDs = new cl_platform_id[Nb_Of_Platforms];
	if (!Platform_IDs) {
		cout << endl << "HOST-Error: Out of Memory during memory allocation for Platform_IDs" << endl << endl;
		return EXIT_FAILURE;
	}

	errCode = clGetPlatformIDs(Nb_Of_Platforms, Platform_IDs, NULL);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to get the available platforms" << endl << endl;
		return EXIT_FAILURE;
	}

	Platform_Detected = false;
	for (ui = 0; ui < Nb_Of_Platforms; ui++) {

		errCode = clGetPlatformInfo(Platform_IDs[ui], CL_PLATFORM_VENDOR, 0, NULL, &size);
		if (errCode != CL_SUCCESS) {
			cout << endl << "HOST-Error: Failed to get the size of the Platform parameter " << "CL_PLATFORM_VENDOR" << " value " << endl << endl;
			return EXIT_FAILURE;
		}

		platform_info = new char[size];
		if (!platform_info) {
			cout << endl << "HOST-Error: Out of Memory during memory allocation for Platform Parameter " << "CL_PLATFORM_VENDOR" << endl << endl;
			return EXIT_FAILURE;
		}

		errCode = clGetPlatformInfo(Platform_IDs[ui], CL_PLATFORM_VENDOR, size, platform_info , NULL);
		if (errCode != CL_SUCCESS) {
			cout << endl << "HOST-Error: Failed to get the " << "CL_PLATFORM_VENDOR" << " platform info" << endl << endl;
			return EXIT_FAILURE;
		}

		if (strcmp(platform_info, Target_Platform_Vendor) == 0) {
			Platform_Detected        = true;
			Target_Platform_ID       = Platform_IDs[ui];
			#ifdef ALL_MESSAGES
			cout << "HOST-Info: Selected platform            : " << Target_Platform_Vendor << endl << endl;
			#endif
		}
	}

	if (Platform_Detected == false) {
		cout << endl << "HOST-Error: Failed to get detect " << Target_Platform_Vendor << " platform" << endl << endl;
		return EXIT_FAILURE;
	}

	// ------------------------------------------------------------------------------------
	// Step 2.2:  Get All Devices for selected platform Target_Platform_ID
	//            then search for CL_DEVICE_NAME = Target_Device_Name
	// ------------------------------------------------------------------------------------
	errCode = clGetDeviceIDs(Target_Platform_ID, CL_DEVICE_TYPE_ALL, 0, NULL, &Nb_Of_Devices);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to get the number of available Devices" << endl << endl;
		return EXIT_FAILURE;
	}
	#ifdef ALL_MESSAGES
	cout << "HOST-Info: Number of available devices  : " << Nb_Of_Devices << endl;
	#endif

	Device_IDs = new cl_device_id[Nb_Of_Devices];
	if (!Device_IDs) {
		cout << endl << "HOST-Error: Out of Memory during memory allocation for Device_IDs" << endl << endl;
		return EXIT_FAILURE;
	}

	errCode = clGetDeviceIDs(Target_Platform_ID, CL_DEVICE_TYPE_ALL, Nb_Of_Devices, Device_IDs, NULL);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to get available Devices" << endl << endl;
		return EXIT_FAILURE;
	}

	Device_Detected = false;
	for (ui = 0; ui < Nb_Of_Devices; ui++) {
		errCode = clGetDeviceInfo(Device_IDs[ui], CL_DEVICE_NAME, 0, NULL, &size);
		if (errCode != CL_SUCCESS) {
			cout << endl << "HOST-Error: Failed to get the size of the Device parameter value " << "CL_DEVICE_NAME" << endl << endl;
			return EXIT_FAILURE;
		}

		device_info = new char[size];
		if (!device_info) {
			cout << endl << "HOST-Error: Out of Memory during memory allocation for Device parameter " << "CL_DEVICE_NAME" << " value " << endl << endl;
			return EXIT_FAILURE;
		}

		errCode = clGetDeviceInfo(Device_IDs[ui], CL_DEVICE_NAME, size, device_info, NULL);
		if (errCode != CL_SUCCESS) {
			cout << endl << "HOST-Error: Failed to get the " << "CL_DEVICE_NAME" << " device info" << endl << endl;
			return EXIT_FAILURE;
		}

		if (strcmp(device_info, Target_Device_Name) == 0) {
			Device_Detected        = true;
			Target_Device_ID       = Device_IDs[ui];
		}
	}

	if (Device_Detected == false) {
		cout << endl << "HOST-Error: Failed to get detect " << Target_Device_Name << " device" << endl << endl;
		return EXIT_FAILURE;
	} else {
		#ifdef ALL_MESSAGES
		cout << "HOST-Info: Selected device              : " << Target_Device_Name << endl << endl;
		#endif
	}

	// ------------------------------------------------------------------------------------
	// Step 2.3: Create Context
	// ------------------------------------------------------------------------------------
	#ifdef ALL_MESSAGES
	cout << "HOST-Info: Creating Context ... " << endl;
	#endif
	Context = clCreateContext(0, 1, &Target_Device_ID, NULL, NULL, &errCode);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to create a Context" << endl << endl;
		return EXIT_FAILURE;
	}

	// ------------------------------------------------------------------------------------
	// Step 2.4: Create Command Queue
	// ------------------------------------------------------------------------------------
	#ifdef ALL_MESSAGES
	cout << "HOST-Info: Creating Command Queue ... " << endl;
	#endif
	Command_Queue = clCreateCommandQueue(Context, Target_Device_ID, CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE | CL_QUEUE_PROFILING_ENABLE, &errCode);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to create a Command Queue" << endl << endl;
		return EXIT_FAILURE;
	}

	// ============================================================================
	// Step 3: Create Program and Kernel
	// ============================================================================
	#ifdef ALL_MESSAGES
	cout << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	cout << "HOST-Info: (Step 3) Create Program and Kernels                           " << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	#endif

	unsigned char *xclbin_Memory;
	int program_length;

	#ifdef ALL_MESSAGES
	cout << "HOST-Info: Loading " << xclbinFilename << " binary file to memory ..." << endl;
	#endif

	program_length = loadFile2Memory(xclbinFilename, (char **) &xclbin_Memory);
	if (program_length < 0) {
		cout << endl << "HOST-Error: Failed to load " << xclbinFilename << " binary file to memory" << endl << endl;
		return EXIT_FAILURE;
	}

	size_t     Program_Length_in_Bytes;
	cl_program Program;
	cl_int     Binary_Status;

	#ifdef ALL_MESSAGES
	cout << "HOST-Info: Creating Program with Binary ..." << endl;
	#endif
	Program_Length_in_Bytes = program_length;
	Program = clCreateProgramWithBinary(Context, 1, &Target_Device_ID, &Program_Length_in_Bytes,
	                                    (const unsigned char **) &xclbin_Memory, &Binary_Status, &errCode);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to create a Program from a Binary" << endl << endl;
		return EXIT_FAILURE;
	}

	#ifdef ALL_MESSAGES
	cout << "HOST-Info: Building the Program ..." << endl;
	#endif

	errCode = clBuildProgram(Program, 1, &Target_Device_ID, NULL, NULL, NULL);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to build a Program Executable" << endl << endl;
		return EXIT_FAILURE;
	}

	cl_kernel K_ctrl, K_mover[MLP_NMV], K_collect, K_pre, K_post;

	#ifdef ALL_MESSAGES
	cout << "HOST-Info: Creating the Kernels: pre_feedforward_layernorm_hls, mlp_ctrl, mlp_mover x"
	     << MLP_NMV << ", mlp_collect, post_feedforward_layernorm_hls ..." << endl;
	cout << "HOST-Info:   (mlp_engine x3 are free-running: no arguments, never enqueued)" << endl;
	#endif
	K_pre = clCreateKernel(Program, "pre_feedforward_layernorm_hls", &errCode);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to create K_pre (pre_feedforward_layernorm_hls)" << endl << endl;
		return EXIT_FAILURE;
	}
	K_post = clCreateKernel(Program, "post_feedforward_layernorm_hls", &errCode);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to create K_post (post_feedforward_layernorm_hls)" << endl << endl;
		return EXIT_FAILURE;
	}
	K_ctrl = clCreateKernel(Program, "mlp_ctrl", &errCode);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to create K_ctrl" << endl << endl;
		return EXIT_FAILURE;
	}

	// The MLP_NMV movers are compute units of ONE kernel, so each has to be
	// requested by CU name -- "mlp_mover" alone would bind to whichever CU XRT
	// picks and the other three would never start.  CU j reads HBM[8j..8j+7]
	// (mlp_link.cfg), which is what fixes the host-side argument split below.
	for (int j = 0; j < MLP_NMV; ++j) {
		char kname[64];
		snprintf(kname, sizeof kname, "mlp_mover:{mlp_mover_%d}", j + 1);
		K_mover[j] = clCreateKernel(Program, kname, &errCode);
		if (errCode != CL_SUCCESS) {
			cout << endl << "HOST-Error: Failed to create " << kname << endl << endl;
			return EXIT_FAILURE;
		}
	}

	K_collect = clCreateKernel(Program, "mlp_collect", &errCode);
	if (errCode != CL_SUCCESS) {
		cout << endl << "HOST-Error: Failed to create K_collect" << endl << endl;
		return EXIT_FAILURE;
	}

	// ================================================================
	// Step 4: Prepare Data to Run Kernel
	// ================================================================
	#ifdef ALL_MESSAGES
	cout << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	cout << "HOST-Info: (Step 4) Prepare Data to Run Kernel                           " << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	#endif

	// ------------------------------------------------------------------
	// Step 4.1: Allocate the HBM channel images and the control vectors
	// ------------------------------------------------------------------
	unsigned char *ch_img[MLP_NPC];
	for (int p = 0; p < MLP_NPC; ++p)
		ch_img[p] = (unsigned char *)aligned_alloc_or_die(MLP_CH_BYTES, "HBM channel image");

	// The control-plane vectors.  r_g / r_u stay plain INT32 arrays, read by
	// mlp_ctrl as 512-bit words (16 contiguous INT32, little endian).  x_q is
	// a plain INT8 array of 1536 bytes -- pre_ffn's ap_int<8> output, read by
	// mlp_ctrl as 128-bit words.  acc1 is INT26 sign-extended into int32 (what
	// residual_addA's tap_out will hold), p and delta24 are int32 slots.  All
	// 64 B aligned (posix_memalign(4096)) and whole words long.
	//   PLRAM[0]: acc1 (6 KB), x_q (1.5 KB), r_g (48 KB), r_u (48 KB)
	//   PLRAM[1]: p (6 KB), delta24 (6 KB)
	int         *acc1  = (int *)aligned_alloc_or_die(MLP_RMS_D    * sizeof(int), "acc1");
	signed char *xq8   = (signed char *)aligned_alloc_or_die(MLP_XQ_BYTES, "x_q");
	int         *r_g   = (int *)aligned_alloc_or_die(MLP_F        * sizeof(int), "r_g");
	int         *r_u   = (int *)aligned_alloc_or_die(MLP_F        * sizeof(int), "r_u");
	int         *P_RES = (int *)aligned_alloc_or_die(MLP_N_DOWN   * sizeof(int), "p");
	int         *Y_RES = (int *)aligned_alloc_or_die(MLP_N_DOWN   * sizeof(int), "delta24");
	static int   x_q[MLP_K];                         // golden-side x_q (int)
	memset(acc1, 0, MLP_RMS_D * sizeof(int));
	memset(xq8, 0, MLP_XQ_BYTES);
	memset(P_RES, 0, MLP_N_DOWN * sizeof(int));
	memset(Y_RES, 0, MLP_N_DOWN * sizeof(int));

	// per-case reference outputs, hardware outputs and coverage counters.
	// The reference chain is run for EVERY case up front so that no host-side
	// compute sits between two kernel launches and pollutes the profiling
	// window.
	signed char **gold_x = new signed char *[NB_CASES];   // x_q (ref / input)
	signed char **hw_x   = new signed char *[NB_CASES];   // x_q read back
	int       **gold_p = new int    *[NB_CASES];   // mlp_golden raw MAC
	int       **hw_p   = new int    *[NB_CASES];   // mlp_collect raw MAC
	int       **gold_y = new int    *[NB_CASES];   // rms_ref_post_ffn(gold_p)
	int       **hw_y   = new int    *[NB_CASES];   // post_ffn delta24
	int        *ref_py = new int[NB_CASES];        // chain: rms_ref vs Python golden
	mlp_cov_t  *cov    = new mlp_cov_t[NB_CASES];
	for (int c = 0; c < NB_CASES; ++c) {
		gold_x[c] = new signed char[MLP_K];
		hw_x[c]   = new signed char[MLP_K];
		gold_p[c] = new int[MLP_N_DOWN];
		hw_p[c]   = new int[MLP_N_DOWN];
		gold_y[c] = new int[MLP_N_DOWN];
		hw_y[c]   = new int[MLP_N_DOWN];
		ref_py[c] = 0;
	}

	// mlp_load_layer fills one contiguous [32][MLP_CH_BYTES] block in the
	// files' region layout (the golden model and the packing self-check read
	// it that way).  Each channel is then re-ordered into the HBM UPLOAD ORDER
	// (kernel.h) while it is copied into the page-aligned per-channel
	// allocation that backs its HBM buffer, so the movers read it sequentially.
	static mlp_layer_t layer;
	cout << "HOST-Info: Loading layer " << MLP_LAYER_IDX << " weights / scales into "
	     << MLP_NPC << " HBM channel images ("
	     << MLP_NPC * (long)MLP_CH_BYTES / (1024 * 1024) << " MB) ... ";
	cout.flush();
	{
		static mlp_img_t staging;
		if (mlp_load_layer(layer_dir, staging, &layer)) {
			cout << endl << "HOST-Error: cannot load the layer export from "
			     << layer_dir << endl;
			return EXIT_FAILURE;
		}
		cout << "done" << endl;
		if (mlp_check_packing(staging, &layer)) {
			cout << "HOST-Error: HBM packing contract self-check FAILED" << endl;
			return EXIT_FAILURE;
		}
		cout << "HOST-Info: packing contract self-check  : ok" << endl;
		for (int p = 0; p < MLP_NPC; ++p)
			mlp_interleave_for_mover(staging[p], ch_img[p]);
		mlp_shuffle_for_intake(ch_img);
		cout << "HOST-Info: HBM images re-ordered for sequential mover reads (beat 3*a+s)"
		     << " and transposed for the engine intake" << endl;
	}

	// requant multipliers: from the checkpoint scales, once per layer
	if (mlp_layer_requant(&layer, r_g, r_u)) {
		cout << "HOST-Error: a requant multiplier does not fit INT32" << endl;
		return EXIT_FAILURE;
	}
	cout << "HOST-Info: S_IN " << MLP_S_IN << "  S_G " << MLP_S_G << "  S_U " << MLP_S_U
	     << "  S_H " << MLP_S_H << "  S_Y " << MLP_S_Y
	     << "  (G' Q" << 16 - MLP_GLUT_FRAC << "." << MLP_GLUT_FRAC << ")" << endl;

	// ------------------------------------------------------------------
	// Step 4.2: Create Buffers in Global Memory
	//   Every weight image is pinned to its own HBM pseudo-channel so that the
	//   SLR0 data movers reach all 32 AXI ports locally (zero SLL).  The bank
	//   assignment is unchanged by the four-mover split -- image p still lives
	//   in HBM[p]; all that changed is which of the four CUs reads it.
	// ------------------------------------------------------------------
	#ifdef ALL_MESSAGES
	cout << "HOST-Info: Allocating buffers in Global Memory ..." << endl;
	#endif

	cl_mem GlobMem_W[MLP_NPC];
	cl_mem_ext_ptr_t ext_W[MLP_NPC];

	for (int p = 0; p < MLP_NPC; ++p) {
		memset(&ext_W[p], 0, sizeof(cl_mem_ext_ptr_t));
		ext_W[p].obj   = ch_img[p];
		ext_W[p].param = 0;
		ext_W[p].flags = XCL_MEM_TOPOLOGY | (unsigned)p;      // HBM[p]
		GlobMem_W[p] = clCreateBuffer(Context,
		                CL_MEM_READ_ONLY | CL_MEM_EXT_PTR_XILINX | CL_MEM_USE_HOST_PTR,
		                MLP_CH_BYTES, &ext_W[p], &errCode);
		if (errCode != CL_SUCCESS) {
			cout << endl << "Host-Error: Failed to allocate HBM buffer " << p << endl << endl;
			return EXIT_FAILURE;
		}
	}

	// x_q and p are READ_WRITE: each is written by one kernel and read by the
	// next (and by the host); the host also writes x_q in the x_q cases.
	cl_int e2 = CL_SUCCESS;
	cl_mem GlobMem_acc1 = clCreateBuffer(Context, CL_MEM_READ_ONLY  | CL_MEM_USE_HOST_PTR, MLP_RMS_D  * sizeof(int), acc1,  &errCode); e2 |= errCode;
	cl_mem GlobMem_x    = clCreateBuffer(Context, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, MLP_XQ_BYTES,              xq8,   &errCode); e2 |= errCode;
	cl_mem GlobMem_rg   = clCreateBuffer(Context, CL_MEM_READ_ONLY  | CL_MEM_USE_HOST_PTR, MLP_F      * sizeof(int), r_g,   &errCode); e2 |= errCode;
	cl_mem GlobMem_ru   = clCreateBuffer(Context, CL_MEM_READ_ONLY  | CL_MEM_USE_HOST_PTR, MLP_F      * sizeof(int), r_u,   &errCode); e2 |= errCode;
	cl_mem GlobMem_p    = clCreateBuffer(Context, CL_MEM_READ_WRITE | CL_MEM_USE_HOST_PTR, MLP_N_DOWN * sizeof(int), P_RES, &errCode); e2 |= errCode;
	cl_mem GlobMem_y    = clCreateBuffer(Context, CL_MEM_WRITE_ONLY | CL_MEM_USE_HOST_PTR, MLP_N_DOWN * sizeof(int), Y_RES, &errCode); e2 |= errCode;
	if (e2 != CL_SUCCESS) {
		cout << endl << "Host-Error: Failed to allocate the control-plane buffers" << endl << endl;
		return EXIT_FAILURE;
	}

	// ============================================================================
	// Step 5: Set Kernel Arguments and Run the Application
	//         mover j args 0..7 : w_hbm_0 .. w_hbm_7  = HBM[8j .. 8j+7]
	//         pre_ffn args 0..2 : acc1, layer_idx, x_q              (PLRAM[0])
	//         ctrl    args 0..2 : x_q, r_g, r_u                     (PLRAM[0])
	//         collect arg  0    : p                                 (PLRAM[1])
	//         post_ffn args 0..2: p, layer_idx, delta24             (PLRAM[1])
	// ============================================================================
	// events: one weight upload + (input, output) per case; MLP_KPC kernel
	// slots per case (pre_ffn's slot stays empty in the x_q cases)
	const int Nb_Of_Mem_Events = 1 + 2 * NB_CASES;
	const int Nb_Of_Exe_Events = MLP_KPC * NB_CASES;
	cl_event *Mem_op_event = new cl_event[Nb_Of_Mem_Events];
	cl_event *K_exe_event  = new cl_event[Nb_Of_Exe_Events];

	#ifdef ALL_MESSAGES
	cout << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	cout << "HOST-Info: (Step 5) Run Application                                      " << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	cout << "HOST-Info: Setting Kernel arguments (mover " << MLP_NB_ARGS_MOVER
	     << " x" << MLP_NMV << ", ctrl " << MLP_NB_ARGS_CTRL
	     << ", collect " << MLP_NB_ARGS_COLLECT
	     << ", pre_ffn / post_ffn " << MLP_NB_ARGS_RMS << ") ..." << endl;
	#endif

	errCode = CL_SUCCESS;

	// Mover CU j gets the MLP_NPC_MV channel images its sp= lines bind it to.
	// The kernel numbers its ports 0..MLP_NPC_MV-1 whatever CU it is, so the
	// host has to apply the same j * MLP_NPC_MV offset the link does -- a
	// mismatch here would feed an engine another block's weights and fail the
	// bit-exact check rather than crash.
	for (int j = 0; j < MLP_NMV; ++j)
		for (int p = 0; p < MLP_NPC_MV; ++p)
			errCode |= clSetKernelArg(K_mover[j], p, sizeof(cl_mem),
			                          &GlobMem_W[j * MLP_NPC_MV + p]);

	// NOTE: AXI4-Stream ports consume kernel argument indices too and must be
	// left unset ("Invalid stream_argument value for kernel arg" otherwise), so
	// every kernel declares its pointers BEFORE its stream ports and only the
	// indices below exist for the host.
	errCode |= clSetKernelArg(K_ctrl, 0, sizeof(cl_mem), &GlobMem_x);
	errCode |= clSetKernelArg(K_ctrl, 1, sizeof(cl_mem), &GlobMem_rg);
	errCode |= clSetKernelArg(K_ctrl, 2, sizeof(cl_mem), &GlobMem_ru);

	errCode |= clSetKernelArg(K_collect, 0, sizeof(cl_mem), &GlobMem_p);

	// The RMSNorm kernels take the layer at run time; the MLP is built for
	// MLP_LAYER_IDX (gelu_luts.h), so both get exactly that.
	const int rms_layer = MLP_LAYER_IDX;
	errCode |= clSetKernelArg(K_pre,  0, sizeof(cl_mem), &GlobMem_acc1);
	errCode |= clSetKernelArg(K_pre,  1, sizeof(int),    &rms_layer);
	errCode |= clSetKernelArg(K_pre,  2, sizeof(cl_mem), &GlobMem_x);

	errCode |= clSetKernelArg(K_post, 0, sizeof(cl_mem), &GlobMem_p);
	errCode |= clSetKernelArg(K_post, 1, sizeof(int),    &rms_layer);
	errCode |= clSetKernelArg(K_post, 2, sizeof(cl_mem), &GlobMem_y);

	if (errCode != CL_SUCCESS) {
		cout << endl << "Host-ERROR: Failed to set Kernel arguments" << endl << endl;
		return EXIT_FAILURE;
	}

	// ------------------------------------------------------------------
	// Step 5.2: Run the reference chain for every case FIRST
	//   x_q    : chain cases rms_ref_pre_ffn(acc1), x_q cases mlp_gen_x
	//   p      : mlp_golden(x_q)                (integer, independent C model)
	//   delta24: rms_ref_post_ffn(p)            (the package's C++ = method A)
	//   Doing it here (rather than between kernel launches) keeps the
	//   device timeline free of host compute, so the profiling window in
	//   Step 7 contains device activity only.
	// ------------------------------------------------------------------
	cout << "HOST-Info: Running the reference chain for " << NB_CASES
	     << " case(s) ..." << endl;
	{
		static int       g_h [MLP_F];
		static long long g_ps[MLP_N_DOWN];
		for (int c = 0; c < NB_CASES; ++c) {
			if (IS_CHAIN(c)) {
				const rms_pfn_case_t *t = CHAIN_OF(c);
				rms_ref_pre_ffn(t->x, MLP_LAYER_IDX, gold_x[c]);
				// sanity of the CPU build of the reference itself: it must
				// reproduce the Python golden's codes stored with the vector
				for (int i = 0; i < MLP_K; ++i)
					if (gold_x[c][i] != t->expected[i]) ++ref_py[c];
				for (int i = 0; i < MLP_K; ++i) x_q[i] = gold_x[c][i];
			} else {
				mlp_gen_x(&layer, x_q, c);
				for (int i = 0; i < MLP_K; ++i) gold_x[c][i] = (signed char)x_q[i];
			}
			mlp_golden(&layer, x_q, r_g, r_u, g_h, g_ps, &cov[c]);
			for (int j = 0; j < MLP_N_DOWN; ++j) gold_p[c][j] = (int)g_ps[j];
			rms_ref_post_ffn(gold_p[c], MLP_LAYER_IDX, gold_y[c]);

			cout << "HOST-Info:   case " << setw(3) << c << "  "
			     << left << setw(12) << CASE_NAME(c) << right
			     << "  p [" << cov[c].p_min << ", " << cov[c].p_max << "]"
			     << "  clamps " << cov[c].qg_sat << "/" << cov[c].qu_sat
			     << "/" << cov[c].h_sat
			     << "  LUT " << cov[c].lut_hits << "/256"
			     << "  fq_h_mis " << cov[c].fq_h_mis;
			if (IS_CHAIN(c))
				cout << "  (pfn #" << CHAIN_OF(c)->index
				     << (CHAIN_OF(c)->saturated ? ", mean_sq saturated" : "")
				     << ", ref vs python " << ref_py[c] << " mismatch)";
			cout << endl;
		}
	}

	// ------------------------------------------------------------------
	// Step 5.3: Upload the weights ONCE
	//   14.16 MB of INT2 weights are resident in HBM for the whole run;
	//   only the activation vector is refreshed per case (r_g / r_u belong
	//   to the layer and are uploaded with it).  This is
	//   also what makes the per-case kernel time a meaningful per-token
	//   number instead of one dominated by a weight reload.
	// ------------------------------------------------------------------
	#ifdef ALL_MESSAGES
	cout << "HOST_Info: Copy weights to Global Memory (once) ..." << endl;
	#endif

	cl_mem W_Buffers[MLP_NPC];
	for (int p = 0; p < MLP_NPC; ++p) W_Buffers[p] = GlobMem_W[p];

	errCode = clEnqueueMigrateMemObjects(Command_Queue, MLP_NPC, W_Buffers, 0, 0, NULL, &Mem_op_event[0]);
	if (errCode != CL_SUCCESS) {
		cout << endl << "Host-Error: Failed to write the weight buffers to Global Memory" << endl << endl;
		return EXIT_FAILURE;
	}
	clFinish(Command_Queue);

	// ------------------------------------------------------------------
	// Step 5.4: One kernel launch per test case
	// ------------------------------------------------------------------
	// Kernel slots that were really enqueued (pre_ffn only in chain cases);
	// the profiling in Step 7 must not touch the others.
	bool *K_used = new bool[Nb_Of_Exe_Events];
	for (int i = 0; i < Nb_Of_Exe_Events; ++i) K_used[i] = false;

	for (int c = 0; c < NB_CASES; ++c) {
		const bool chain_case = IS_CHAIN(c);

		// Refresh the case's input in place: the cl_mem objects are
		// CL_MEM_USE_HOST_PTR views of exactly these arrays (the requant
		// vectors are re-migrated unchanged, they are tiny).
		//   chain case : acc1 -> pre_ffn writes x_q on the device
		//   x_q case   : the host writes x_q, pre_ffn is not launched
		cl_mem In_Buffers[3];
		if (chain_case) {
			memcpy(acc1, CHAIN_OF(c)->x, MLP_RMS_D * sizeof(int));
			In_Buffers[0] = GlobMem_acc1;
		} else {
			for (int i = 0; i < MLP_K; ++i) xq8[i] = gold_x[c][i];
			In_Buffers[0] = GlobMem_x;
		}
		In_Buffers[1] = GlobMem_rg;
		In_Buffers[2] = GlobMem_ru;

		errCode = clEnqueueMigrateMemObjects(Command_Queue, 3, In_Buffers, 0, 0, NULL,
		                                     &Mem_op_event[1 + 2 * c]);
		if (errCode != CL_SUCCESS) {
			cout << endl << "Host-Error: Failed to write the input vectors (case " << c << ")" << endl << endl;
			return EXIT_FAILURE;
		}

		errCode = clEnqueueBarrierWithWaitList(Command_Queue, 0, NULL, NULL);
		if (errCode != CL_SUCCESS) {
			cout << endl << "HOST-Error: Failed to Submit BarrierWithWaitList" << endl << endl;
			return EXIT_FAILURE;
		}

		cout << "HOST-Info: Submitting Kernels "
		     << (chain_case ? "pre_ffn + " : "")
		     << "mlp_collect + mlp_mover x" << MLP_NMV
		     << " + mlp_ctrl + post_ffn, case " << c
		     << " (" << CASE_NAME(c) << ") ..." << endl;

		// The collector is enqueued FIRST and simply blocks on its three
		// partial-sum streams; the movers and the control kernel then start
		// the token.  The queue is out of order, so all six run concurrently
		// -- which they must, the collector drains the engines while the
		// movers are still feeding them.  The two RMSNorm kernels are ordered
		// by events: mlp_ctrl waits for pre_ffn (it reads the x_q pre_ffn
		// writes), post_ffn waits for mlp_collect (it reads p).
		errCode = clEnqueueTask(Command_Queue, K_collect, 0, NULL,
		                        &K_exe_event[MLP_KEV_COLLECT(c)]);
		if (errCode != CL_SUCCESS) {
			cout << endl << "HOST-Error: Failed to submit K_collect (case " << c << ")" << endl << endl;
			return EXIT_FAILURE;
		}
		K_used[MLP_KEV_COLLECT(c)] = true;

		// The movers go in before the control kernel on purpose.  An engine
		// reads its whole control block BEFORE it touches a weight lane, so
		// the movers simply fill their 512-deep lane FIFOs and back off until
		// mlp_ctrl has run; starting them early just hides their launch
		// latency.  There is no deadlock either way -- the control lanes come
		// from a different CU, so a full weight FIFO cannot block them.
		for (int j = 0; j < MLP_NMV; ++j) {
			errCode = clEnqueueTask(Command_Queue, K_mover[j], 0, NULL,
			                        &K_exe_event[MLP_KEV_MOVER(c, j)]);
			if (errCode != CL_SUCCESS) {
				cout << endl << "HOST-Error: Failed to submit K_mover[" << j
				     << "] (case " << c << ")" << endl << endl;
				return EXIT_FAILURE;
			}
			K_used[MLP_KEV_MOVER(c, j)] = true;
		}

		// chain case: pre_ffn writes x_q; mlp_ctrl must not start before it
		// is done.  x_q case: x_q is already in place (barrier above).
		if (chain_case) {
			errCode = clEnqueueTask(Command_Queue, K_pre, 0, NULL,
			                        &K_exe_event[MLP_KEV_PRE(c)]);
			if (errCode != CL_SUCCESS) {
				cout << endl << "HOST-Error: Failed to submit K_pre (case " << c << ")" << endl << endl;
				return EXIT_FAILURE;
			}
			K_used[MLP_KEV_PRE(c)] = true;
		}

		errCode = clEnqueueTask(Command_Queue, K_ctrl,
		                        chain_case ? 1 : 0,
		                        chain_case ? &K_exe_event[MLP_KEV_PRE(c)] : NULL,
		                        &K_exe_event[MLP_KEV_CTRL(c)]);
		if (errCode != CL_SUCCESS) {
			cout << endl << "HOST-Error: Failed to submit K_ctrl (case " << c << ")" << endl << endl;
			return EXIT_FAILURE;
		}
		K_used[MLP_KEV_CTRL(c)] = true;

		// post_ffn reads p, which the collector writes
		errCode = clEnqueueTask(Command_Queue, K_post, 1, &K_exe_event[MLP_KEV_COLLECT(c)],
		                        &K_exe_event[MLP_KEV_POST(c)]);
		if (errCode != CL_SUCCESS) {
			cout << endl << "HOST-Error: Failed to submit K_post (case " << c << ")" << endl << endl;
			return EXIT_FAILURE;
		}
		K_used[MLP_KEV_POST(c)] = true;

		// Read back all three stages: delta24 (the result), p and x_q (the
		// two hand-over buffers, checked against the reference as well).
		// post_ffn ends after the collector, the collector after mlp_ctrl has
		// sent its last word; waiting on post_ffn and mlp_ctrl covers all.
		{
			cl_mem Out_Buffers[3] = { GlobMem_y, GlobMem_p, GlobMem_x };
			cl_event wait2[2] = { K_exe_event[MLP_KEV_POST(c)], K_exe_event[MLP_KEV_CTRL(c)] };
			errCode = clEnqueueMigrateMemObjects(Command_Queue, 3, Out_Buffers,
			                                     CL_MIGRATE_MEM_OBJECT_HOST, 2, wait2,
			                                     &Mem_op_event[2 + 2 * c]);
		}
		if (errCode != CL_SUCCESS) {
			cout << endl << "Host-Error: Failed to submit Copy Results (case " << c << ")" << endl << endl;
			return EXIT_FAILURE;
		}

		clFinish(Command_Queue);
		memcpy(hw_x[c], xq8, MLP_K);
		memcpy(hw_p[c], P_RES, MLP_N_DOWN * sizeof(int));
		// delta24 sits in 4-byte slots of which post_ffn writes only the low
		// three bytes (ap_int<24>, WSTRB 0x7): sign-extend bit 23
		for (int j = 0; j < MLP_N_DOWN; ++j) hw_y[c][j] = rms_sext24(Y_RES[j]);
	}

	cout << endl << "HOST_Info: All " << NB_CASES << " case(s) completed" << endl;

	// ============================================================================
	// Step 6: Processing Output Results
	// ============================================================================
	#ifdef ALL_MESSAGES
	cout << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	cout << "HOST-Info: (Step 6) Store and Check the Output Results                   " << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	#endif

	// ------------------------------------------------------
	// Step 6.1: Store every case's output results in RES.txt
	// ------------------------------------------------------
	char Output_File_Name[] = "RES.txt";
	cout << "HOST_Info: Store output results in: " << Output_File_Name << endl;

	fstream RES_File;
	RES_File.open(Output_File_Name, ios::out);
	if (! RES_File.is_open()) {
		cout << endl << "HOST-Error: Failed to open the " << Output_File_Name << " file for write" << endl << endl;
		return EXIT_FAILURE;
	}

	for (int c = 0; c < NB_CASES; c++) {
		RES_File << "# case " << c << "  " << CASE_NAME(c)
		         << (IS_CHAIN(c) ? "  (chain: acc1 -> pre_ffn -> MLP -> post_ffn)"
		                         : "  (x_q case: MLP -> post_ffn)") << endl;
		RES_File << "#     j  x_q_hw x_q_ref        p_hw      p_gold  delta24_hw delta24_ref  delta24_hw/128" << endl;
		for (int j = 0; j < MLP_N_DOWN; j++) {
			RES_File << setw(7) << j
			         << setw(8)  << (int)hw_x[c][j]
			         << setw(8)  << (int)gold_x[c][j]
			         << setw(12) << hw_p[c][j]
			         << setw(12) << gold_p[c][j]
			         << setw(12) << hw_y[c][j]
			         << setw(12) << gold_y[c][j]
			         << setw(16) << fixed << setprecision(6) << hw_y[c][j] / 128.0
			         << endl;
		}
		RES_File << endl;
	}
	RES_File.close();

	// ------------------------------------------------------
	// Step 6.2: Check correctness, case by case
	// ------------------------------------------------------
	bool   error_detected = false;
	int    Max_Number_Of_Failures = 5;
	int    nb_failed_cases = 0;

	cout << endl << "Host-Info: =============================================================" << endl;
	cout <<         "Host-Info: Verifying every stage against the reference chain (bit-exact)" << endl;
	cout <<         "Host-Info:   x_q     (chain cases) pre_ffn  vs rms_ref_pre_ffn(acc1)"     << endl;
	cout <<         "Host-Info:   p       raw INT32 MAC     vs mlp_golden(x_q)"               << endl;
	cout <<         "Host-Info:   delta24 post_ffn (INT24@F7) vs rms_ref_post_ffn(golden p)"   << endl;
	cout <<         "Host-Info:   ref_py  (chain cases) rms_ref_pre_ffn vs Python golden codes" << endl;
	cout << "Host-Info: ---------------------------------------------------------------------------------------------" << endl;
	cout << "Host-Info: case  name           x_mis  ref_py   p_mis       p_min      p_max   y_mis    y_min    y_max  res" << endl;
	cout << "Host-Info: ---------------------------------------------------------------------------------------------" << endl;

	for (int c = 0; c < NB_CASES; c++) {
		int x_mis = 0, p_mis = 0, y_mis = 0, nb_printed = 0;
		int y_min = 1 << 30, y_max = -(1 << 30);

		if (IS_CHAIN(c))
			for (int i = 0; i < MLP_K; i++)
				if (hw_x[c][i] != gold_x[c][i]) {
					++x_mis;
					if (nb_printed++ < Max_Number_Of_Failures)
						cout << "Host-Info:   case " << c << " x_q[" << setw(4) << i << "]"
						     << "  expected " << setw(5) << (int)gold_x[c][i]
						     << "  actual " << setw(5) << (int)hw_x[c][i] << "   Error" << endl;
				}
		for (int j = 0; j < MLP_N_DOWN; j++) {
			if (hw_p[c][j] != gold_p[c][j]) {
				++p_mis;
				if (nb_printed++ < Max_Number_Of_Failures)
					cout << "Host-Info:   case " << c << " p[" << setw(4) << j << "]"
					     << "  expected " << setw(9) << gold_p[c][j]
					     << "  actual " << setw(9) << hw_p[c][j] << "   Error" << endl;
			}
			if (hw_y[c][j] != gold_y[c][j]) {
				++y_mis;
				if (nb_printed++ < Max_Number_Of_Failures)
					cout << "Host-Info:   case " << c << " delta24[" << setw(4) << j << "]"
					     << "  expected " << setw(9) << gold_y[c][j]
					     << "  actual " << setw(9) << hw_y[c][j] << "   Error" << endl;
			}
			if (hw_y[c][j] < y_min) y_min = hw_y[c][j];
			if (hw_y[c][j] > y_max) y_max = hw_y[c][j];
		}

		const bool case_bad = x_mis || ref_py[c] || p_mis || y_mis || !mlp_fq_ok(&cov[c]);

		cout << "Host-Info: " << setw(4) << c << "  " << left << setw(13)
		     << CASE_NAME(c) << right;
		if (IS_CHAIN(c)) cout << setw(7) << x_mis << setw(8) << ref_py[c];
		else             cout << setw(7) << "-"   << setw(8) << "-";
		cout << setw(8)  << p_mis
		     << setw(12) << cov[c].p_min
		     << setw(11) << cov[c].p_max
		     << setw(8)  << y_mis
		     << setw(9)  << y_min
		     << setw(9)  << y_max
		     << "  " << (case_bad ? "FAIL" : "pass") << endl;

		if (case_bad) { error_detected = true; ++nb_failed_cases; }
	}

	cout << "Host-Info: ------------------------------------------------------------------------------" << endl;
	cout << "Host-Info: =============================================================" << endl;

	if (error_detected == false) {
		cout << "Host-Info: Test Successful (" << NB_CASES << "/" << NB_CASES << " cases)" << endl;
	} else {
		cout << "Host-Error: Test Failed (" << nb_failed_cases << "/" << NB_CASES
		     << " cases over tolerance)" << endl;
	}

	// ============================================================================
	// Step 7: Custom Profiling
	// ============================================================================
	cout << "HOST-Info: ============================================================= " << endl;
	cout << "HOST-Info: (Step 7) Custom Profiling                                     " << endl;
	cout << "HOST-Info: ============================================================= " << endl;
	// Transfer_1        : the 14.16 MB weight upload, done once
	// Transfer_2,3      : case 0 input vectors / output readback
	// Transfer_4,5      : case 1 ... and so on
	cout << "HOST-Info: Transfer_1 is the one-off " << MLP_NPC * (long)MLP_CH_BYTES / (1024 * 1024)
	     << " MB weight upload; Transfer_2k/2k+1 are case k-1 in/out." << endl;
	cout << "HOST-Info: MLP time per token is the SLOWEST K_mv*_c[c] (they run"  << endl;
	cout << "HOST-Info: concurrently and self-align through the lane FIFOs; the" << endl;
	cout << "HOST-Info: collector and mlp_ctrl overlap them).  K_pre_c[c] runs" << endl;
	cout << "HOST-Info: BEFORE mlp_ctrl and K_post_c[c] AFTER mlp_collect, so the" << endl;
	cout << "HOST-Info: chain latency is pre + MLP + post." << endl;
	cout << "HOST-Info: -- the weight upload is amortized over every token and must" << endl;
	cout << "HOST-Info: NOT be counted per case." << endl;

	// only the kernel slots that were really enqueued (pre_ffn's slot of an
	// x_q case holds no event)
	cl_event *K_ev_used = new cl_event[Nb_Of_Exe_Events];
	string   *list_of_kernel_names = new string[Nb_Of_Exe_Events];
	int       Nb_Of_Kernels = 0;
	for (int c = 0; c < NB_CASES; ++c) {
		const string cs = "_c" + to_string(c);
		for (int k = 0; k < MLP_KPC; ++k) {
			const int e = c * MLP_KPC + k;
			if (!K_used[e]) continue;
			string nm;
			if      (e == MLP_KEV_COLLECT(c)) nm = "K_collect" + cs;
			else if (e == MLP_KEV_CTRL(c))    nm = "K_ctrl"    + cs;
			else if (e == MLP_KEV_PRE(c))     nm = "K_pre"     + cs;
			else if (e == MLP_KEV_POST(c))    nm = "K_post"    + cs;
			else                              nm = "K_mv" + to_string(k - 4) + cs;
			K_ev_used[Nb_Of_Kernels] = K_exe_event[e];
			list_of_kernel_names[Nb_Of_Kernels++] = nm;
		}
	}
	int Nb_Of_Memory_Tranfers = Nb_Of_Mem_Events;
	run_custom_profiling(Nb_Of_Kernels, Nb_Of_Memory_Tranfers, K_ev_used, Mem_op_event, list_of_kernel_names);
	delete[] list_of_kernel_names;
	delete[] K_ev_used;

	// ============================================================================
	// Step 8: Release Allocated Resources
	// ============================================================================
	clReleaseDevice(Target_Device_ID);

	for (int i = 0; i < Nb_Of_Mem_Events; i++) clReleaseEvent(Mem_op_event[i]);
	for (int i = 0; i < Nb_Of_Exe_Events; i++) if (K_used[i]) clReleaseEvent(K_exe_event[i]);

	for (int p = 0; p < MLP_NPC; ++p) clReleaseMemObject(GlobMem_W[p]);
	clReleaseMemObject(GlobMem_acc1);
	clReleaseMemObject(GlobMem_x);
	clReleaseMemObject(GlobMem_rg);
	clReleaseMemObject(GlobMem_ru);
	clReleaseMemObject(GlobMem_p);
	clReleaseMemObject(GlobMem_y);

	clReleaseKernel(K_ctrl);
	for (int j = 0; j < MLP_NMV; ++j) clReleaseKernel(K_mover[j]);
	clReleaseKernel(K_collect);
	clReleaseKernel(K_pre);
	clReleaseKernel(K_post);
	clReleaseProgram(Program);
	clReleaseCommandQueue(Command_Queue);
	clReleaseContext(Context);

	delete[] Platform_IDs;
	delete[] Device_IDs;
	delete[] Mem_op_event;
	delete[] K_exe_event;
	delete[] K_used;
	for (int c = 0; c < NB_CASES; ++c) {
		delete[] gold_x[c]; delete[] hw_x[c];
		delete[] gold_p[c]; delete[] hw_p[c];
		delete[] gold_y[c]; delete[] hw_y[c];
	}
	delete[] gold_x;  delete[] hw_x;  delete[] gold_p;  delete[] hw_p;
	delete[] gold_y;  delete[] hw_y;  delete[] ref_py;  delete[] cov;
	free(chain);
	mlp_free_layer(&layer);
	for (int p = 0; p < MLP_NPC; ++p) free(ch_img[p]);
	free(acc1); free(xq8); free(r_g); free(r_u);
	free(P_RES); free(Y_RES);

	cout << endl << "HOST-Info: DONE" << endl << endl;

	return (error_detected ? EXIT_FAILURE : EXIT_SUCCESS);
}
