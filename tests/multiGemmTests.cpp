#include "multiGemmTests.hpp"
#include "vtfBacktrace.hpp"
#include "vtfCommandLine.hpp"
#include "vtfContext.hpp"
#include "vtfProgramCollection.hpp"
#include "vtfDSBMgr.hpp"
#include "vtfZPipeline.hpp"
#include "vtfZCommandBuffer.hpp"
#include "vtfFloat16.hpp"
#include "vtfZUtils.hpp"
#include "vtfTemplateUtils.hpp"
#include "vtfMatrix.hpp"
#include "vtfIotaUtils.hpp"

namespace
{
using namespace vtf;

struct Params
{
	add_cref<std::string> assets;
	Params(add_cref<std::string> assets_)
		: assets(assets_) {}
	uint32_t LANES = INVALID_UINT32;
	uint32_t tiles_m = 1;
	uint32_t tiles_k = 1;
	uint32_t tiles_n = 1;
	float diag = 1.0f;
	float eps = 0.125f;
	static inline const uint32_t RAPORT_SIZE = 256;
	bool noBuildAlways = false;
	bool heap = false;
	bool bindless = false;

	struct OP_MASK {
		uint32_t isCopy : 1;
		uint32_t useSharedMem : 1;
		void updateOpMask(add_ref<Params> p);
		uint32_t get() const { return *(add_cptr<uint32_t>)(this); }
	} opMask;
	bool isCopy = false;
	bool useSharedMem = false;
	static_assert(sizeof(OP_MASK) == sizeof(uint32_t), "???");

	static OptionParser<Params> getParser(add_ref<Params>);
	void genPreamble(add_ref<std::ostream>) const;
	static inline VkCooperativeMatrixPropertiesKHR matFloat16 = {
		VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
		nullptr,
		16, // uint32_t              MSize;
		16, // uint32_t              NSize;
		16, // uint32_t              KSize;
		VK_COMPONENT_TYPE_FLOAT16_KHR, // VkComponentTypeKHR    AType;
		VK_COMPONENT_TYPE_FLOAT16_KHR, // VkComponentTypeKHR    BType;
		VK_COMPONENT_TYPE_FLOAT32_KHR, // VkComponentTypeKHR    CType;
		VK_COMPONENT_TYPE_FLOAT32_KHR, // VkComponentTypeKHR    ResultType;
		VK_FALSE,					   // VkBool32              saturatingAccumulation;
		VK_SCOPE_SUBGROUP_KHR,		   // VkScopeKHR            scope;
	};
};
constexpr Option optionNoBuildAlways{ "--no-build-always", 0 };
constexpr Option optionDescriptorHeap{ "--heap", 0 };
constexpr Option optionBindless{ "--bindless", 0 };
constexpr Option optionIsCopy{ "--copy", 0 };
constexpr Option optionUseSharedMem{ "--shared", 0 };
constexpr Option optionTilesM{ "-tiles_m", 1 };
constexpr Option optionTilesK{ "-tiles_k", 1 };
constexpr Option optionTilesN{ "-tiles_n", 1 };
constexpr Option optionDiag{ "-diag", 1 };
constexpr Option optionEps{ "-eps", 1 };
OptionParser<Params> Params::getParser(add_ref<Params> p)
{
	OptionParser<Params> op(p);
	OptionFlags flags(OptionFlag::PrintDefault);

	op.addOption(&Params::noBuildAlways, optionNoBuildAlways,
		"Prevents from building the shaders each time an application is run.",
		{ p.noBuildAlways });

	op.addOption(&Params::heap, optionDescriptorHeap,
		"Use descriptor heap insetad of legacy descriptor set.",
		{ p.heap });

	const std::string optionBindlessDesc =
		"Use bindless shader instead of classic set/binding. "
		"Implies \'" + std::string(optionDescriptorHeap.name) + "\' option.";
	op.addOption(&Params::bindless, optionBindless, optionBindlessDesc, { p.bindless });

	op.addOption(&Params::tiles_m, optionTilesM, "Declare tile count (m)", { p.tiles_m }, flags);
	op.addOption(&Params::tiles_k, optionTilesK, "Declare tile count (k)", { p.tiles_k }, flags);
	op.addOption(&Params::tiles_n, optionTilesN, "Declare tile count (n)", { p.tiles_n }, flags);

	op.addOption(&Params::isCopy, optionIsCopy,
		"Perform Copying/GEMM operation instead of GEMM only.", { p.isCopy });
	op.addOption(&Params::useSharedMem, optionUseSharedMem,
		"Perform indirect copy matrices to shared memory.", { p.useSharedMem });
	op.addOption(&Params::diag, optionDiag,
		"A value for main diag of matrices in Copying/GEMM operations. "
		"Usually they are an identity matrices, however they can have another value",
		{ p.diag }, flags);
	op.addOption(&Params::eps, optionEps,
		"An epsilon value used for matrices comparison", { p.eps }, flags);

	return op;
}
void Params::genPreamble(add_ref<std::ostream> str) const
{
	OP_MASK isCopyMask{};
	isCopyMask.isCopy = opMask.isCopy;

	OP_MASK useSharedMemMask{};
	useSharedMemMask.useSharedMem = opMask.useSharedMem;

	str << " -DRAPORT_SIZE=" << RAPORT_SIZE
		//<< " -DA_SIZE=" << (matFloat16.MSize * matFloat16.KSize)
		//<< " -DB_SIZE=" << (matFloat16.KSize * matFloat16.NSize)
		//<< " -DC_SIZE=" << (matFloat16.MSize * matFloat16.NSize)
		//<< " -DR_SIZE=" << (matFloat16.MSize * matFloat16.NSize * tiles_m * tiles_n)
		<< " -DTILES_M=" << tiles_m
		<< " -DTILES_K=" << tiles_k
		<< " -DTILES_N=" << tiles_n
		<< " -DA_LENGTH=" << (tiles_m * tiles_k)
		<< " -DB_LENGTH=" << (tiles_k * tiles_n)
		<< " -DC_LENGTH=" << (tiles_m * tiles_n)
		<< " -DTILES_M=" << tiles_m
		<< " -DTILES_K=" << tiles_k
		<< " -DTILES_N=" << tiles_n;
}
void Params::OP_MASK::updateOpMask(add_ref<Params> p)
{
	p.opMask.isCopy = p.isCopy ? 1 : 0;
	p.opMask.useSharedMem = p.useSharedMem ? 1 : 0;
}
std::vector<VkCooperativeMatrixPropertiesKHR> getCooperativeMatrixProperties(ZDevice device)
{
	add_cref<ZDeviceInterface> di = device.getInterface();
	const VkPhysicalDevice physDevice = *device.getParam<ZPhysicalDevice>();
	uint32_t propertyCount = 0;
	VKASSERT(VTF_CALL_CHECK(di.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR,
							physDevice, &propertyCount, nullptr));
	ASSERTMSG(propertyCount != 0, "Property count must not be zero");
	std::vector<VkCooperativeMatrixPropertiesKHR> props(propertyCount);
	for (add_ref<VkCooperativeMatrixPropertiesKHR> p : props)
		p.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
	VKASSERT(VTF_CALL_CHECK(di.vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR,
							physDevice, &propertyCount, props.data()));
	return props;
}

size_t findMatrixProperties(
	add_cref<VkCooperativeMatrixPropertiesKHR> props, bool ignoreSizes,
	add_cref<std::vector<VkCooperativeMatrixPropertiesKHR>> list)
{
	auto sizeMatches = [&](add_cref<VkCooperativeMatrixPropertiesKHR> p)
	{
		if (ignoreSizes) return true;
		return p.MSize == props.MSize
			&& p.NSize == props.NSize
			&& p.KSize == props.KSize;
	};

	for (size_t i = 0; i < list.size(); ++i)
	{
		add_cref<VkCooperativeMatrixPropertiesKHR> p(list.at(i));

		if (sizeMatches(p)
			&& p.AType == props.AType
			&& p.BType == props.BType
			&& p.CType == props.CType
			&& p.ResultType == props.ResultType
			&& p.scope == props.scope)
		{
			return i;
		}
	}
	return INVALID_SIZE_T;
}

TriLogicInt executeTest(add_ref<VulkanContext> ctx, add_cref<Params> params);
TriLogicInt prepareTest(add_cref<TestRecord> record, add_ref<CommandLine> cmdLine)
{
	add_cref<GlobalAppFlags> gf(getGlobalAppFlags());
	Params params(record.assets);
	OptionParser<Params> op = params.getParser(params);
	op.parse(cmdLine);
	add_cref<OptionParserState> state = op.getState();

	if (state.hasHelp) {
		op.printOptions(std::cout);
		return {};
	}
	if (state.hasErrors) {
		std::cout << state.messagesText() << std::endl;
		return 1;
	}

	auto onEnablingFeatures = [&](add_ref<DeviceCaps> caps)
	{
		const auto computeFullSubgroups = &VkPhysicalDeviceSubgroupSizeControlFeatures::computeFullSubgroups;
		caps.addUpdateFeatureIf(computeFullSubgroups).checkSupported("computeFullSubgroups");
		caps.addExtension(VK_EXT_SUBGROUP_SIZE_CONTROL_EXTENSION_NAME);

		const auto cooperativeMatrix = &VkPhysicalDeviceCooperativeMatrixFeaturesKHR::cooperativeMatrix;
		caps.addUpdateFeatureIf(cooperativeMatrix).checkSupported("cooperativeMatrix");
		caps.addExtension(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);

		const auto vulkanMemoryModel = &VkPhysicalDeviceVulkan12Features::vulkanMemoryModel;
		caps.addUpdateFeatureIf(vulkanMemoryModel).checkSupported("vulkanMemoryModel");
		caps.addExtension(VK_KHR_VULKAN_MEMORY_MODEL_EXTENSION_NAME);

		const auto runtimeDescriptorArray = &VkPhysicalDeviceVulkan12Features::runtimeDescriptorArray;
		caps.addUpdateFeatureIf(runtimeDescriptorArray).checkSupported("runtimeDescriptorArray");

		const auto shaderFloat16 = &VkPhysicalDeviceVulkan12Features::shaderFloat16;
		caps.addUpdateFeatureIf(shaderFloat16).checkSupported("shaderFloat16");

		//const auto maintenance4 = &VkPhysicalDeviceVulkan13Features::maintenance4;
		//auto m4 = caps.addUpdateFeatureIf(maintenance4);
		//m4.checkSupported("maintenance4");

		const auto storageBuffer16BitAccess =
			&VkPhysicalDevice16BitStorageFeatures::storageBuffer16BitAccess;
		caps.addUpdateFeatureIf(storageBuffer16BitAccess)
			.checkSupported("storageBuffer16BitAccess");

		const auto uniformAndStorageBuffer16BitAccess =
			&VkPhysicalDevice16BitStorageFeatures::uniformAndStorageBuffer16BitAccess;
		caps.addUpdateFeatureIf(uniformAndStorageBuffer16BitAccess)
			.checkSupported("uniformAndStorageBuffer16BitAccess");

		const auto shaderStorageBufferArrayNonUniformIndexing =
			&VkPhysicalDeviceVulkan12Features::shaderStorageBufferArrayNonUniformIndexing;
		caps.addUpdateFeatureIf(shaderStorageBufferArrayNonUniformIndexing)
			.checkSupported("shaderStorageBufferArrayNonUniformIndexing");

		if (params.heap) {
			onEnablingDescriptorHeapFeatures(caps);
		}
	};

	// --bindless implies --heap
	if (params.bindless) params.heap = true;

	auto printPhysicalDevice = [](ZDevice device)
	{
		::vtf::printPhysicalDevice(device, std::cout);
		std::cout << std::endl;
	};
	VulkanContext ctx(record.name, gf.layers, {}, {}, onEnablingFeatures, Version(1, 3), gf.debugPrintfEnabled);
	printPhysicalDevice(ctx.device);

	{
		const auto coopMatProperties = getCooperativeMatrixProperties(ctx.device);
		const size_t idx = findMatrixProperties(Params::matFloat16, true, coopMatProperties);
		if (idx == INVALID_SIZE_T)
		{
			std::cout << "Unsupported matrix type\n";
			return {};
		}
		else
		{
			Params::matFloat16 = coopMatProperties[idx];

			VkPhysicalDeviceSubgroupProperties sp{};
			sp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
			deviceGetPhysicalProperties2(ctx.device.getParam<ZPhysicalDevice>(), &sp);
			params.LANES = sp.subgroupSize;
		}
	}

	if (params.tiles_m == 0) params.tiles_m = 1;
	if (params.tiles_k == 0) params.tiles_k = 1;
	if (params.tiles_n == 0) params.tiles_n = 1;
	params.opMask.updateOpMask(params);

	return executeTest(ctx, params);
}

struct Bindings
{
	uint32_t offsets = INVALID_UINT32;
	uint32_t raport = INVALID_UINT32;
	uint32_t A_buffers = INVALID_UINT32;
	uint32_t B_buffers = INVALID_UINT32;
	uint32_t C_buffers = INVALID_UINT32;
	uint32_t R_buffer = INVALID_UINT32;
	uint32_t A_identity = INVALID_UINT32;
	uint32_t B_identity = INVALID_UINT32;
	uint32_t X_integers = INVALID_UINT32;
	uint32_t Y_integers = INVALID_UINT32;
	uint32_t X_array = INVALID_UINT32;
	uint32_t Y_array = INVALID_UINT32;
	void genPreamble(add_ref<std::ostream> str) const {
		str << " -DRAPORT=" << raport;
		str << " -DA_BUFFERS=" << A_buffers;
		str << " -DB_BUFFERS=" << B_buffers;
		str << " -DC_BUFFERS=" << C_buffers;
		str << " -DR_BUFFER=" << R_buffer;
		str << " -DA_IDENTITY=" << A_identity;
		str << " -DB_IDENTITY=" << B_identity;
		str << " -DX_INTEGERS=" << X_integers;
		str << " -DY_INTEGERS=" << Y_integers;
		str << " -DX_ARRAY=" << X_array;
		str << " -DY_ARRAY=" << Y_array;
	}
	void validate() const {
		ASSERTION(offsets == 0
			&& raport != INVALID_UINT32
			&& A_buffers != INVALID_UINT32
			&& B_buffers != INVALID_UINT32
			&& C_buffers != INVALID_UINT32
			&& R_buffer != INVALID_UINT32
			&& A_identity != INVALID_UINT32
			&& B_identity != INVALID_UINT32
			&& X_integers != INVALID_UINT32
			&& X_array != INVALID_UINT32
			&& Y_array != INVALID_UINT32
		);
	}
};

struct PushConstant
{
	PushConstant(add_cref<Params> p)
		: tiles_m(p.tiles_m), tiles_k(p.tiles_k), tiles_n(p.tiles_n), opMask(p.opMask.get())
	{
	}
	uint32_t tiles_m, tiles_k, tiles_n;
	uint32_t opMask;
	void validate() const {
		ASSERTION(tiles_m != 0 && tiles_k != 0 && tiles_n != 0);
	}
	void getPreamble(add_ref<std::ostream>, add_cref<Params>) const
	{
	}
};

std::array<ZShaderModule, 2>
buildProgram(
	ZDevice device,
	add_cref<Params> params,
	add_cref<Bindings> bindings,
	add_cref<PushConstant> pc)
{
	std::ostringstream preamble;
	params.genPreamble(preamble);
	bindings.genPreamble(preamble);
	pc.getPreamble(preamble, params);

	ProgramCollection		programs(device, params.assets);
	if (params.bindless)
	{
		ASSERTMSG(params.heap, "Heap must be enabled for bindless");
	}
	const char* file = (params.heap || params.bindless) ? "tiles_heap.comp" : "tiles.comp";
	programs.addFromFile(VK_SHADER_STAGE_COMPUTE_BIT, file, {}, preamble.str());
	programs.buildAndVerify	(Version(1,3), Version(1,3), true, false, false == params.noBuildAlways);
	ZShaderModule			shader = programs.getShader(VK_SHADER_STAGE_COMPUTE_BIT);
    return { shader, ZShaderModule() };
}

Bindings declareDescriptors(add_ref<LayoutManager> lm, add_cref<PushConstant> pc, add_cref<Params> params)
{
	pc.validate();
	const auto M = params.matFloat16.MSize;
	const auto K = params.matFloat16.KSize;
	const auto N = params.matFloat16.NSize;
	const auto A_elems = M * K;
	const auto B_elems = K * N;
	const auto CR_elems = M * N;

	const auto usage = ZBufferUsageStorageUniform +
		(params.heap ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

	Bindings bindings{};

	// Always at binding 0
	ZBuffer offsets = createBuffer<uint32_t>(lm.device, 256, usage);

	ZBuffer raport = createBuffer<uint32_t>(lm.device, params.RAPORT_SIZE, usage);

	const uint32_t a_tiles = pc.tiles_m * pc.tiles_k;
	std::vector<ZBuffer> A_buffers; A_buffers.reserve(a_tiles);
	for (uint32_t a = 0; a < a_tiles; ++a)
		A_buffers.push_back(createBuffer<Float16>(lm.device, A_elems, usage));

	const uint32_t b_tiles = pc.tiles_k * pc.tiles_n;
	std::vector<ZBuffer> B_buffers; B_buffers.reserve(b_tiles);
	for (uint32_t b = 0; b < b_tiles; ++b)
		B_buffers.push_back(createBuffer<Float16>(lm.device, B_elems, usage));

	// Includes pc.tiles_k for OP_COPY
	const uint32_t c_tiles = pc.tiles_m * pc.tiles_k * pc.tiles_n;
	std::vector<ZBuffer> C_buffers; C_buffers.reserve(c_tiles);
	for (uint32_t c = 0; c < c_tiles; ++c)
		C_buffers.push_back(createBuffer<float>(lm.device, CR_elems, usage));

	ZBuffer R_buffer = createBuffer<float>(lm.device, CR_elems * pc.tiles_m * pc.tiles_n, usage);

	ZBuffer A_identity = createBuffer<Float16>(lm.device, A_elems, usage);
	ZBuffer B_identity = createBuffer<Float16>(lm.device, B_elems, usage);

	ZBuffer X_integers = createBuffer<uint32_t>(lm.device, 256, usage);
	ZBuffer Y_integers = createBuffer<uint32_t>(lm.device, 256, usage);

	std::vector<ZBuffer> X_array; X_array.reserve(4);
	std::vector<ZBuffer> Y_array; Y_array.reserve(4);
	for (uint32_t i = 0; i < 4; ++i)
	{
		X_array.push_back(createBuffer<uint32_t>(lm.device, 256, usage));
		Y_array.push_back(createBuffer<uint32_t>(lm.device, 256, usage));
	}

	bindings.offsets	= lm.addBinding		(0, offsets, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.raport		= lm.addBinding		(20, raport, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.A_buffers	= lm.addArrayBinding(40, A_buffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.B_buffers	= lm.addArrayBinding(60, B_buffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.C_buffers	= lm.addArrayBinding(80, C_buffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.R_buffer	= lm.addBinding		(100, R_buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.A_identity = lm.addBinding		(120, A_identity, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.B_identity	= lm.addBinding		(140, B_identity, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	// max binding number must be less than sizeof offsets (256)
	bindings.X_integers = lm.addBinding(160, X_integers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.Y_integers = lm.addBinding(180, Y_integers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.X_array	= lm.addArrayBinding(200, X_array, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
	bindings.Y_array	= lm.addArrayBinding(220, Y_array, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

	bindings.validate();

	return bindings;
}

void populateDescriptors(
	add_ref<LayoutManager> lm, add_cref<Bindings> b,
	add_cref<PushConstant> pc, add_cref<Params> p)
{
	const float values[]{ +4.0f, -2.0f, +1.0f, 0.0f, -0.5f, +0.25f, -0.125f };

	const uint32_t tiles_a = lm.getBindingArrayElementCount(b.A_buffers);
	ASSERTION(pc.tiles_m * pc.tiles_k == tiles_a);
	for (uint32_t a_tile = 0; a_tile < tiles_a; ++a_tile)
	{
		const auto elems = lm.getBindingElementCount(b.A_buffers, a_tile);
		std::vector<Float16> A_data(elems);
		for (uint32_t a = 0; a < elems; ++a)
			A_data[a] = Float16(values[(a + a_tile + 1) % std::size(values)]);
		LayoutManager::BindingRW rw;
		rw.descriptorArrayElement = a_tile;
		rw.requestedElementCount = elems;
		lm.writeBinding(b.A_buffers, A_data, rw);
	}

	const uint32_t tiles_b = lm.getBindingArrayElementCount(b.B_buffers);
	ASSERTION(pc.tiles_k * pc.tiles_n == tiles_b);
	for (uint32_t b_tile = 0; b_tile < tiles_b; ++b_tile)
	{
		const auto elems = lm.getBindingElementCount(b.B_buffers, b_tile);
		std::vector<Float16> B_data(elems);
		for (uint32_t bb = 0; bb < elems; ++bb)
			B_data[bb] = Float16(values[(bb + b_tile + 2) % std::size(values)]);
		LayoutManager::BindingRW rw;
		rw.descriptorArrayElement = b_tile;
		rw.requestedElementCount = elems;
		lm.writeBinding(b.B_buffers, B_data, rw);
	}

	{
		const auto elems = lm.getBindingElementCount(b.C_buffers);
		std::vector<Float16> C_data(elems, Float16(0.0f));
		const uint32_t tiles_c = lm.getBindingArrayElementCount(b.C_buffers);
		ASSERTION(pc.tiles_m * pc.tiles_k * pc.tiles_n == tiles_c);
		for (uint32_t c_tile = 0; c_tile < tiles_c; ++c_tile)
		{
			LayoutManager::BindingRW rw;
			rw.descriptorArrayElement = c_tile;
			rw.requestedElementCount = elems;
			lm.writeBinding(b.C_buffers, C_data, rw);
		}
	}

	{
		const auto identityA32 = naive_matrix::makeIdentityMatrix(
			p.matFloat16.MSize, p.matFloat16.KSize, p.diag);
		std::vector<Float16> identityA16(identityA32.size());
		std::transform(identityA32.begin(), identityA32.end(), identityA16.begin(),
			[](float x) { return Float16(x); });
		lm.writeBinding(b.A_identity, identityA16);
	}

	{
		const auto identityB32 = naive_matrix::makeIdentityMatrix(
			p.matFloat16.KSize, p.matFloat16.NSize, p.diag);
		std::vector<Float16> identityB16(identityB32.size());
		std::transform(identityB32.begin(), identityB32.end(), identityB16.begin(),
			[](float x) { return Float16(x); });
		lm.writeBinding(b.B_identity, identityB16);
	}

	std::vector<uint32_t> xy(256);
	iotav(xy, 12u);
	lm.writeBinding(b.X_integers, xy);
	iotav(xy, 911u);
	lm.writeBinding(b.Y_integers, xy);

	for (uint32_t i = 0; i < 4; ++i)
	{
		LayoutManager::BindingRW rw;
		rw.descriptorArrayElement = i;

		iotav(xy, (i + 1) * 256);
		lm.writeBinding(b.X_array, xy, rw);

		iotav(xy, (i + 1 + 4) * 256);
		lm.writeBinding(b.Y_array, xy, rw);
	}
}

void loadTileMatrix(
	add_ref<std::vector<float>> mat, add_ref<LayoutManager> lm,
	add_cref<Bindings> b, uint32_t binding, uint32_t index)
{
	std::vector<Float16> m16;
	LayoutManager::BindingRW rw;
	rw.descriptorArrayElement = index;
	ASSERTION(index < lm.getBindingArrayElementCount(binding));
	rw.requestedElementCount = lm.getBindingElementCount(binding);
	if (b.A_buffers == binding || b.B_buffers == binding
		|| b.A_identity == binding || b.B_identity == binding)
	{
		lm.readBinding(binding, m16, rw);
		mat.resize(m16.size());
		std::fill(mat.begin(), mat.end(), 0.0f);
		std::transform(m16.begin(), m16.end(), mat.begin(),
			[](add_cref<Float16> f) { return static_cast<float>(f); });
	}
	else if (b.C_buffers == binding)
	{
		mat.resize(rw.requestedElementCount);
		std::fill(mat.begin(), mat.end(), 0.0f);
		lm.readBinding(binding, mat, rw);
	}
	else
	{
		ASSERTFALSE("Unknown binding ", binding);
	}

}

uint32_t testCopyMatrices(
	add_ref<LayoutManager> lm, add_cref<Bindings> b,
	add_cref<PushConstant> pc, add_cref<Params> p)
{
	using Mat = std::vector<float>;
	using namespace naive_matrix;
	std::tuple<size_t, size_t, size_t> diff{};

	Mat identA, identB;
	loadTileMatrix(identA, lm, b, b.A_identity, 0);
	loadTileMatrix(identB, lm, b, b.B_identity, 0);

	// const float values[]{ +4.0f, -2.0f, +1.0f, 0.0f, -0.5f, +0.25f, -0.125f };
	// A[0] = [ -2.0f, +1.0f, 0.0f, -0.5f, +0.25f, -0.125f, +4.0f, ... }
	// A[1] = { +1.0f, 0.0f, -0.5f, +0.25f, -0.125f, +4.0f, -2.0f, ... }
	// A[2] = { 0.0f, -0.5f, +0.25f, -0.125f, +4.0f, -2.0f, +1.0f, ... }
	size_t diff_accumulator = 0;

	for (uint32_t m = 0; m < pc.tiles_m; ++m)
	{
		for (uint32_t n = 0; n < pc.tiles_n; ++n)
		{
			for (uint32_t k = 0; k < pc.tiles_k; ++k)
			{
				Mat C, X;
				const uint32_t c_index = (m * pc.tiles_k + k) * pc.tiles_n + n;
				loadTileMatrix(C, lm, b, b.C_buffers, c_index);

				if (((m + n) % 2) == 0)
				{
					Mat A;
					const uint32_t a_index = m * pc.tiles_k + k;
					loadTileMatrix(A, lm, b, b.A_buffers, a_index);
					X = mulMatrices(A, identB, p.matFloat16.KSize);
				}
				else
				{
					Mat B;
					const uint32_t b_index = k * pc.tiles_n + n;
					loadTileMatrix(B, lm, b, b.B_buffers, b_index);
					X = mulMatrices(identA, B, p.matFloat16.KSize);
				}

				diff = diffMatrices(C, X, p.matFloat16.KSize);
				std::cout << "Diff: " << std::get<0>(diff) << ", " << std::get<1>(diff) << ", " << std::get<2>(diff) << std::endl;
				diff_accumulator += std::get<0>(diff);
			}
		}
	}

	return static_cast<uint32_t>(diff_accumulator);
}

int readAndPrintDescriptors(
	add_ref<LayoutManager> lm, add_cref<Bindings> b,
	add_cref<PushConstant> pc, add_cref<Params> p)
{
	if (p.isCopy)
	{
		return (int)testCopyMatrices(lm, b, pc, p);
	}

	using Mat = std::vector<float>;

	Mat A(pc.tiles_m * pc.tiles_k * p.matFloat16.MSize * p.matFloat16.KSize);
	Mat B(pc.tiles_k * pc.tiles_n * p.matFloat16.KSize * p.matFloat16.NSize);
	Mat C(pc.tiles_m * pc.tiles_n * p.matFloat16.MSize * p.matFloat16.NSize);

	for (uint32_t m = 0; m < pc.tiles_m; ++m)
	{
		for (uint32_t n = 0; n < pc.tiles_n; ++n)
		{
			Mat sumC(p.matFloat16.MSize * p.matFloat16.NSize, 0.0f);

			for (uint32_t k = 0; k < pc.tiles_k; ++k)
			{
				Mat tileA, tileB;
				{
					const uint32_t a_index = m * pc.tiles_k + k;
					loadTileMatrix(tileA, lm, b, b.A_buffers, a_index);
					naive_matrix::setTileMatrix<float>(A, pc.tiles_k * p.matFloat16.KSize, m, k, p.matFloat16.MSize, p.matFloat16.KSize, tileA);
				}
				{
					const uint32_t b_index = k * pc.tiles_n + n;
					loadTileMatrix(tileB, lm, b, b.B_buffers, b_index);
					naive_matrix::setTileMatrix<float>(B, pc.tiles_n * p.matFloat16.NSize, k, n, p.matFloat16.KSize, p.matFloat16.NSize, tileB);
				}

				Mat tmpC = naive_matrix::mulMatrices(tileA, tileB, p.matFloat16.KSize);
				sumC = naive_matrix::addMatrices(sumC, tmpC);
			}

			Mat tileC;
			{
				const uint32_t c_index = m * pc.tiles_n + n;
				loadTileMatrix(tileC, lm, b, b.C_buffers, c_index);
				naive_matrix::setTileMatrix<float>(C, pc.tiles_n * p.matFloat16.NSize, m, n, p.matFloat16.MSize, p.matFloat16.NSize, tileC);
			}

			const auto partial_diff = naive_matrix::diffMatrices(sumC, tileC, p.matFloat16.NSize);
			std::cout << "Partial Diff: " << std::get<0>(partial_diff) << ", "
				<< std::get<1>(partial_diff) << ", "
				<< std::get<2>(partial_diff) << std::endl;
		}
	}

	Mat refC = naive_matrix::mulMatrices(A, B, pc.tiles_k * p.matFloat16.KSize);
	const auto diffC = naive_matrix::diffMatrices(C, refC, pc.tiles_n * p.matFloat16.NSize);
	std::cout << "DiffC: " << std::get<0>(diffC) << ", " << std::get<1>(diffC) << ", " << std::get<2>(diffC) << std::endl;

	Mat R;
	lm.readBinding(b.R_buffer, R);
	const auto diffR = naive_matrix::diffMatrices(R, refC, pc.tiles_n * p.matFloat16.NSize);
	std::cout << "DiffR: " << std::get<0>(diffR) << ", " << std::get<1>(diffR) << ", " << std::get<2>(diffR) << std::endl;

	return static_cast<int>(std::get<0>(diffR));
}

void printRaport(add_ref<LayoutManager> lm, add_cref<Bindings> b, add_cref<Params> p)
{
	std::vector<uint32_t> raportData;
	lm.readBinding(b.raport, raportData);
	std::cout << "Jarek zegarek " << std::endl
		<< "LANES:" << raportData[0] << ", "
		<< "M:" << raportData[1] << ", "
		<< "K:" << raportData[2] << ", "
		<< "N:" << raportData[3] << std::endl
		<< "tiles_m:" << raportData[4] << ", "
		<< "tiles_k:" << raportData[5] << ", "
		<< "tiles_n:" << raportData[6] << std::endl
		<< "gl_NumWorkGroups.x:" << raportData[7] << ", "
		<< "gl_NumWorkGroups.y:" << raportData[8] << ", "
		<< "gl_NumWorkGroups.z:" << raportData[9] << std::endl
		<< "gl_WorkGroupSize.x:" << raportData[10] << ", "
		<< "gl_WorkGroupSize.y:" << raportData[11] << ", "
		<< "gl_WorkGroupSize.z:" << raportData[12] << std::endl
		<< "A_buffers[0].data.length():" << raportData[13] << ", "
		<< "B_buffers[0].data.length():" << raportData[14] << ", "
		<< "C_buffers[0].data.length():" << raportData[15] << ", "
		<< "R_buffer.data.length():" << raportData[16] << std::endl
		<< "RAPORT_SIZE:" << raportData[17] << ", "
		<< "A_SIZE:" << raportData[18] << ", "
		<< "B_SIZE:" << raportData[19] << ", "
		<< "C_SIZE:" << raportData[20] << ", "
		<< "R_SIZE:" << raportData[21] << std::endl
		<< "A_LENGTH:" << raportData[22] << ", "
		<< "B_LENGTH:" << raportData[23] << ", "
		<< "C_LENGTH:" << raportData[24] << std::endl
		<< "isCopy:" << raportData[25] << ", "
		<< "useSharedMem:" << raportData[26];

	if (p.heap)
	{
		std::cout << std::endl
			<< "offsets[RAPORT]:" << raportData[40] << ", "
			<< "offsets[A_BUFFERS]:" << raportData[41] << ", "
			<< "offsets[B_BUFFERS]:" << raportData[42] << ", "
			<< "offsets[C_BUFFERS]:" << raportData[43] << ", "
			<< "offsets[R_BUFFER]:" << raportData[44] << std::endl
			<< "offsets[A_IDENTITY]:" << raportData[45] << ", "
			<< "offsets[B_IDENTITY]:" << raportData[46];
	}
	
	std::cout << std::endl;
}

void executeSetPipeline(ZCommandPool cmdPool, ZPipeline pipeline, add_cref<PushConstant> pc)
{
	std::cout << "Execute " << __func__ << "(...)" << std::endl;
	OneShotCommandBuffer cmd(cmdPool);
	commandBufferBindPipeline(cmd, pipeline);
	commandBufferPushConstants(cmd, pipelineGetLayout(pipeline), pc);
	commandBufferDispatch(cmd, UVec3(pc.tiles_m, pc.tiles_n, 1));
}

void executeHeapPipeline(add_ref<LayoutManager> lm, ZCommandPool cmdPool, ZPipeline pipeline, add_cref<PushConstant> pc)
{
	std::cout << "Execute " << __func__ << "(...)" << std::endl;
	ZBuffer	heap = lm.createDescriptorHeap();
	const std::vector<LayoutManager::HeapOffset> offsets = lm.getDescriptorHeapOffsets();
	std::vector<uint32_t> bindings(lm.getBindingElementCount(0));
	for (add_cref< LayoutManager::HeapOffset> o : offsets)
	{
		std::cout << o << std::endl;
		bindings[o.binding] = o.offset;
	}
	lm.writeBinding(0, bindings);

	{
		OneShotCommandBuffer cmd(cmdPool);
		commandBufferPushData(cmd, 0, &pc, sizeof(pc));
		commandBufferBindResourceHeap(cmd, heap);
		commandBufferBindPipeline(cmd, pipeline, false);
		commandBufferDispatch(cmd, UVec3(pc.tiles_m, pc.tiles_n, 1));
	}
}

[[maybe_unused]] void executeHeapLoopTest(add_ref<VulkanContext> ctx, add_cref<Params> params)
{
    const auto M = params.matFloat16.MSize;
    const auto K = params.matFloat16.KSize;
    const auto N = params.matFloat16.NSize;
    //const auto A_elems = M * K;
    //const auto B_elems = K * N;
    //const auto CR_elems = M * N;
    ZSpecEntry<uint32_t> entryM(M, 11);
    ZSpecEntry<uint32_t> entryK(K, 13);
    ZSpecEntry<uint32_t> entryN(N, 17);
    ZSpecEntry<uint32_t> entryLANES(params.LANES, 19);
    ZSpecEntry<uint32_t> entryOP_MASK(params.opMask.get(), 23);
    ZSpecializationInfo specInfo(entryM, entryK, entryN, entryLANES, entryOP_MASK);

    const ZDistType<FullSubgroups, bool>	fullSubgroups(true);
    ZCommandPool    cmdPool		= createCommandPool(ctx.device, ctx.computeQueue);

    LayoutManager	lm			(ctx.device, cmdPool);
    const ZBufferUsageFlags usage = ZBufferUsageStorageUniform + VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    ZBuffer mkn = createBuffer<uint32_t>(ctx.device, 3, usage);
    ZBuffer src = createBuffer<uint32_t>(ctx.device, params.tiles_m * params.tiles_k * params.tiles_n, usage);
    ZBuffer dst = createBuffer<uint32_t>(ctx.device, params.tiles_m * params.tiles_k * params.tiles_n, usage);
    const uint32_t mkn_binding = lm.addBinding(17, mkn, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    const uint32_t src_binding = lm.addBinding(13, src, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER);
    const uint32_t dst_binding = lm.addBinding(19, dst, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    const std::string preamble = [&] {
        std::ostringstream os;
        os << " -DMKN_BINDING=" << mkn_binding;
        os << " -DSRC_BINDING=" << src_binding;
        os << " -DDST_BINDING=" << dst_binding;
        return os.str();
    }();

}

TriLogicInt executeTest(add_ref<VulkanContext> ctx, add_cref<Params> params)
{
	const auto M = params.matFloat16.MSize;
	const auto K = params.matFloat16.KSize;
	const auto N = params.matFloat16.NSize;
	//const auto A_elems = M * K;
	//const auto B_elems = K * N;
	//const auto CR_elems = M * N;
	ZSpecEntry<uint32_t> entryM(M, 11);
	ZSpecEntry<uint32_t> entryK(K, 13);
	ZSpecEntry<uint32_t> entryN(N, 17);
	ZSpecEntry<uint32_t> entryLANES(params.LANES, 19);
	ZSpecEntry<uint32_t> entryOP_MASK(params.opMask.get(), 23);
	ZSpecializationInfo specInfo(entryM, entryK, entryN, entryLANES, entryOP_MASK);

	const PushConstant		pc				(params);
	ZPushRange<PushConstant> pushRange;

	const ZDistType<FullSubgroups, bool>	fullSubgroups(true);

	ZCommandPool    cmdPool		= createCommandPool(ctx.device, ctx.computeQueue);
	LayoutManager	lm			(ctx.device, cmdPool);
	const Bindings	bindings	= declareDescriptors(lm, pc, params);
    ZShaderModule	shader		= buildProgram(ctx.device, params, bindings, pc)[0];
	ZPipeline       pipeline	= [&]
					{
						if (params.heap) {
							const ZDistType<Flags2, VkPipelineCreateFlags2> flags =
								VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
							const ZDescriptorHeapMappings mappings =
								params.bindless ? ZDescriptorHeapMappings() : lm.getDescriptorHeapMappings();
							return createComputePipeline(shader, specInfo, mappings, flags, fullSubgroups);
						}
						ZDescriptorSetLayout	dsLayout = lm.createDescriptorSetLayout();
						ZPipelineLayout			pipelineLayout = lm.createPipelineLayout({ dsLayout }, pushRange);
						return createComputePipeline(shader, pipelineLayout, specInfo, fullSubgroups);
					}();

	populateDescriptors(lm, bindings, pc, params);

	if (params.heap)
		executeHeapPipeline(lm, cmdPool, pipeline, pc);
	else
		executeSetPipeline(cmdPool, pipeline, pc);

	printRaport(lm, bindings, params);

	std::cout << std::endl;

	const auto res = readAndPrintDescriptors(lm, bindings, pc, params);

	return res;
}

} // unnamed namespace

template<> struct TestRecorder<MULTI_GEMM>
{
	static bool record(TestRecord&);
};
bool TestRecorder<MULTI_GEMM>::record(TestRecord& record)
{
	record.name = "multi_gemm";
	record.call = &prepareTest;
	return true;
}
