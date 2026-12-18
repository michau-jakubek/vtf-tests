#include "multiGemmTests.hpp"
#include "vtfBacktrace.hpp"
#include "vtfCommandLine.hpp"
#include "vtfContext.hpp"
#include "vtfProgramCollection.hpp"
#include "vtfCooperativeMatrixUtils.hpp"
#include "vtfDSBMgr.hpp"
#include "vtfZPipeline.hpp"
#include "vtfZCommandBuffer.hpp"
#include "vtfFloat16.hpp"
#include "vtfZUtils.hpp"
#include "vtfTemplateUtils.hpp"
#include "vtfMatrix.hpp"
#include "vtfIotaUtils.hpp"
#include "vtfFormatUtils.hpp"
#include "vtfPrettyPrinter.hpp"

#include <charconv>
#include <variant>

namespace
{
using namespace vtf;

constexpr uint32_t cooperativeMatrixLayoutRowMajor = 0;
constexpr uint32_t cooperativeMatrixLayoutColumnMajor = 1;

struct Params
{
	add_cref<std::string> assets;
	Params(add_cref<std::string> assets_)
		: assets(assets_) {}
    uint32_t moreHelp = 0;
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
    uint32_t layout = cooperativeMatrixLayoutRowMajor;

	struct OP_MASK {
		uint32_t isCopy : 1;
		uint32_t useSharedMem : 1;
        uint32_t layoutTest : 1;
		void updateOpMask(add_ref<Params> p);
		uint32_t get() const { return *(add_cptr<uint32_t>)(this); }
	} opMask;
	bool isCopy = false;
	bool useSharedMem = false;
    bool layoutTest = false;
    IVec2 printMatrixA = IVec2(-1, -1);
    IVec2 printMatrixB = IVec2(-1, -1);
    IVec2 printMatrixC = IVec2(-1, -1);
	static_assert(sizeof(OP_MASK) == sizeof(uint32_t), "???");

	static OptionParser<Params> getParser(add_ref<Params>);
	void genPreamble(add_ref<std::ostream>) const;
    void genMatrixPreamble(add_cref<VkCooperativeMatrixPropertiesKHR>, add_ref<std::ostream>) const;
    static inline VkCooperativeMatrixPropertiesKHR currentMatrix = {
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
    bool configurationList = false;
    uint32_t currentConf = 0;

    const float   fConstValue = 0.0625f;
    const int32_t uiConstValue = 0;
};
constexpr Option optionMoreHelp{ "-more-help", 1 };
constexpr Option optionNoBuildAlways{ "--no-build-always", 0 };
constexpr Option optionDescriptorHeap{ "--heap", 0 };
constexpr Option optionBindless{ "--bindless", 0 };
constexpr Option optionConfList{ "--print-conf-list", 0 };
constexpr Option optionCopyTest{ "--copy-test", 0 };
constexpr Option optionLayoutTest{ "--layout-test", 0 };
constexpr Option optionUseSharedMem{ "--shared", 0 };
constexpr Option optionConf{ "-conf", 1 };
constexpr Option optionLayout{ "-layout", 1 };
constexpr Option optionPrintMatrixA{ "-print-matrix-A", 1 };
constexpr Option optionPrintMatrixB{ "-print-matrix-B", 1 };
constexpr Option optionPrintMatrixC{ "-print-matrix-C", 1 };
constexpr Option optionTilesM{ "-tiles_m", 1 };
constexpr Option optionTilesK{ "-tiles_k", 1 };
constexpr Option optionTilesN{ "-tiles_n", 1 };
constexpr Option optionDiag{ "-diag", 1 };
constexpr Option optionEps{ "-eps", 1 };
OptionParser<Params> Params::getParser(add_ref<Params> p)
{
	OptionParser<Params> op(p);
	OptionFlags flags(OptionFlag::PrintDefault);

    op.addOption(&Params::moreHelp, optionMoreHelp,
        "Print more help in different language and exit. "
        "Curreently 1 (in Polish) is available. ", { p.moreHelp });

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

    op.addOption(&Params::configurationList, optionConfList,
                 "Print available configuration list and exit", { p.configurationList });

	op.addOption(&Params::tiles_m, optionTilesM, "Declare tile count (m)", { p.tiles_m }, flags);
	op.addOption(&Params::tiles_k, optionTilesK, "Declare tile count (k)", { p.tiles_k }, flags);
	op.addOption(&Params::tiles_n, optionTilesN, "Declare tile count (n)", { p.tiles_n }, flags);

    op.addOption(&Params::currentConf, optionConf,
                 "Use selected matrix configuration", { p.currentConf }, flags);
    op.addOption(&Params::layout, optionLayout,
                 "Use ColumnMajor layout instead default RowMajor (0).",
                 { p.layout });

    op.addOption(&Params::printMatrixA, optionPrintMatrixA,
                 "Print tile A matrix to the console", { p.printMatrixA }, flags);
    op.addOption(&Params::printMatrixB, optionPrintMatrixB,
                 "Print tile B matrix to the console", { p.printMatrixB }, flags);
    op.addOption(&Params::printMatrixC, optionPrintMatrixC,
                 "Print tile C matrix to the console", { p.printMatrixC }, flags);

    op.addOption(&Params::isCopy, optionCopyTest,
		"Perform Copying/GEMM operation instead of GEMM only.", { p.isCopy });
    op.addOption(&Params::layoutTest, optionLayoutTest,
                 "Perform Layout test only and exit.", { p.layoutTest});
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
void printMoreHelp(uint32_t moreHelp, add_cref<std::string> assets, add_ref<std::ostream> str)
{
    UNREF(moreHelp); // Currently in Polish language only
    streamFile((fs::path(assets) / "help.pl.txt"), str);
}
constexpr std::string_view defineString("#define ");
constexpr std::string_view nlString("\n");
void Params::genPreamble(add_ref<std::ostream> str) const
{
	OP_MASK isCopyMask{};
	isCopyMask.isCopy = opMask.isCopy;

	OP_MASK useSharedMemMask{};
	useSharedMemMask.useSharedMem = opMask.useSharedMem;

    if (getGlobalAppFlags().compilerIndex >= 0) {
        str << " -DRAPORT_SIZE=" << RAPORT_SIZE
            //<< " -DA_SIZE=" << (currentMatrix.MSize * currentMatrix.KSize)
            //<< " -DB_SIZE=" << (currentMatrix.KSize * currentMatrix.NSize)
            //<< " -DC_SIZE=" << (currentMatrix.MSize * currentMatrix.NSize)
            //<< " -DR_SIZE=" << (currentMatrix.MSize * currentMatrix.NSize * tiles_m * tiles_n)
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
    else {
        str << defineString << "RAPORT_SIZE " << RAPORT_SIZE << nlString
            //<< " -DA_SIZE=" << (currentMatrix.MSize * currentMatrix.KSize)
            //<< " -DB_SIZE=" << (currentMatrix.KSize * currentMatrix.NSize)
            //<< " -DC_SIZE=" << (currentMatrix.MSize * currentMatrix.NSize)
            //<< " -DR_SIZE=" << (currentMatrix.MSize * currentMatrix.NSize * tiles_m * tiles_n)
            << defineString << "TILES_M  " << tiles_m << nlString
            << defineString << "TILES_K  " << tiles_k << nlString
            << defineString << "TILES_N  " << tiles_n << nlString
            << defineString << "A_LENGTH " << (tiles_m * tiles_k) << nlString
            << defineString << "B_LENGTH " << (tiles_k * tiles_n) << nlString
            << defineString << "C_LENGTH " << (tiles_m * tiles_n) << nlString
            << defineString << "TILES_M  " << tiles_m << nlString
            << defineString << "TILES_K  " << tiles_k << nlString
            << defineString << "TILES_N  " << tiles_n << nlString;
    }
    genMatrixPreamble(currentMatrix, str);
}
void Params::genMatrixPreamble(
    add_cref<VkCooperativeMatrixPropertiesKHR> m, add_ref<std::ostream> str) const
{
    auto componentToString = [](VkComponentTypeKHR comp)
    {
        switch (comp) {
        case VK_COMPONENT_TYPE_FLOAT64_KHR: return "double";
        case VK_COMPONENT_TYPE_FLOAT32_KHR: return "float";
        case VK_COMPONENT_TYPE_FLOAT16_KHR: return "float16_t";
        case VK_COMPONENT_TYPE_UINT64_KHR: return "uint64_t";
        case VK_COMPONENT_TYPE_SINT64_KHR: return "int64_t";
        case VK_COMPONENT_TYPE_UINT32_KHR: return "uint";
        case VK_COMPONENT_TYPE_SINT32_KHR: return "int";
        case VK_COMPONENT_TYPE_UINT16_KHR: return "uint16_t";
        case VK_COMPONENT_TYPE_SINT16_KHR: return "int16_t";
        case VK_COMPONENT_TYPE_UINT8_KHR: return "uint8_t";
        case VK_COMPONENT_TYPE_SINT8_KHR: return "int8_t";
        default: ASSERTFALSE("Unsupported component type ",
                        VkComponentTypeToString(comp)); break;
        }
        return nlString.data();
    };

    const std::string_view AType(componentToString(m.AType));
    const std::string_view BType(componentToString(m.BType));
    const std::string_view CType(componentToString(m.CType));
    const std::string_view RType(componentToString(m.ResultType));

    if (getGlobalAppFlags().compilerIndex >= 0) {
        str << " -DA_TYPE=" << AType;
        str << " -DB_TYPE=" << BType;
        str << " -DC_TYPE=" << CType;
        str << " -DR_TYPE=" << RType;
    }
    else {
        str << defineString << "A_TYPE " << AType << nlString;
        str << defineString << "B_TYPE " << BType << nlString;
        str << defineString << "C_TYPE " << CType << nlString;
        str << defineString << "R_TYPE " << RType << nlString;
    }
}
void Params::OP_MASK::updateOpMask(add_ref<Params> p)
{
	p.opMask.isCopy = p.isCopy ? 1 : 0;
	p.opMask.useSharedMem = p.useSharedMem ? 1 : 0;
    p.opMask.layoutTest = p.layoutTest ? 1 : 0;
}

namespace ut
{
constexpr VkComponentTypeKHR AvailableComponents[] {
    VK_COMPONENT_TYPE_FLOAT64_KHR,
    VK_COMPONENT_TYPE_FLOAT32_KHR,
    VK_COMPONENT_TYPE_FLOAT16_KHR,
    VK_COMPONENT_TYPE_UINT64_KHR,
    VK_COMPONENT_TYPE_SINT64_KHR,
    VK_COMPONENT_TYPE_UINT32_KHR,
    VK_COMPONENT_TYPE_SINT32_KHR,
    VK_COMPONENT_TYPE_UINT16_KHR,
    VK_COMPONENT_TYPE_SINT16_KHR,
    VK_COMPONENT_TYPE_UINT8_KHR,
    VK_COMPONENT_TYPE_SINT8_KHR,
};
} // namespace ut

TriLogicInt executeTest(add_ref<VulkanContext> ctx, add_cref<Params> params);
TriLogicInt prepareTest(add_cref<TestRecord> record, add_ref<CommandLine> cmdLine)
{
	add_cref<GlobalAppFlags> gf(getGlobalAppFlags());
	Params params(record.assets);
	OptionParser<Params> op = params.getParser(params);
	op.parse(cmdLine);
	add_cref<OptionParserState> state = op.getState();

    if (op.getOptionByName(optionConfList)->getTouched() == false
        && (state.hasHelp || params.moreHelp)) {
        if (state.hasHelp)
            op.printOptions(std::cout);
        if (params.moreHelp)
            printMoreHelp(params.moreHelp, params.assets, std::cout);
		return {};
	}
	if (state.hasErrors) {
		std::cout << state.messagesText() << std::endl;
		return 1;
	}

    if (params.tiles_m == 0) params.tiles_m = 1;
    if (params.tiles_k == 0) params.tiles_k = 1;
    if (params.tiles_n == 0) params.tiles_n = 1;
    params.opMask.updateOpMask(params);

    {
        if (params.printMatrixA.y() >= 0 && params.printMatrixA.x() >= 0)
        {
            if (make_unsigned(params.printMatrixA.y()) >= params.tiles_m) {
                std::cerr << "[ERROR] printMatrixA.row " << params.printMatrixA.y()
                          << " exceeds tiles_m " << params.tiles_m << std::endl;
                return 1;
            }
            if (make_unsigned(params.printMatrixA.x()) >= params.tiles_k) {
                std::cerr << "[ERROR] printMatrixA.col " << params.printMatrixA.x()
                          << " exceeds tiles_k " << params.tiles_k << std::endl;
                return 1;
            }
        }
        if (params.printMatrixB.y() >= 0 && params.printMatrixB.x() >= 0)
        {
            if (make_unsigned(params.printMatrixB.y()) >= params.tiles_k) {
                std::cerr << "[ERROR] printMatrixB.row " << params.printMatrixB.y()
                          << " exceeds tiles_k " << params.tiles_k << std::endl;
                return 1;
            }
            if (make_unsigned(params.printMatrixB.x()) >= params.tiles_n) {
                std::cerr << "[ERROR] printMatrixB.col " << params.printMatrixB.x()
                          << " exceeds tiles_n " << params.tiles_n << std::endl;
                return 1;
            }
        }
        if (params.printMatrixC.y() >= 0 && params.printMatrixC.x() >= 0)
        {
            if (make_unsigned(params.printMatrixC.y()) >= params.tiles_m) {
                std::cerr << "[ERROR] printMatrixC.row " << params.printMatrixC.y()
                          << " exceeds tiles_m " << params.tiles_m << std::endl;
                return 1;
            }
            if (make_unsigned(params.printMatrixC.x()) >= params.tiles_n) {
                std::cerr << "[ERROR] printMatrixC.col " << params.printMatrixC.x()
                          << " exceeds tiles_n " << params.tiles_n << std::endl;
                return 1;
            }
        }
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
    const Version vkVer = gf.vulkanVer < Version(1, 3) ? Version(1, 3) : gf.vulkanVer;
    const Version spvVer = gf.spirvVer < Version(1, 3) ? Version(1, 3) : gf.spirvVer;
    std::cout << "[INFO] Used Vulkan version: " << vkVer << std::endl;
    std::cout << "[INFO] Used SPIR-V version: " << spvVer << std::endl;
    VulkanContext ctx(record.name, gf.layers, {}, {}, onEnablingFeatures, vkVer, gf.debugPrintfEnabled);
	printPhysicalDevice(ctx.device);

    if (params.configurationList)
    {
        if (state.hasHelp) {
            op.printOptions(std::cout);
            std::cout << std::endl;
        }
        printCooperativeMatrixPropertyList(ctx.device, std::cout, "Available configurations:\n");
        return {};
    }

	{
		const auto coopMatProperties = getCooperativeMatrixProperties(ctx.device);
        if (params.currentConf >= std::size(coopMatProperties)) {
            std::cerr << "[ERROR] Selected matrix configuration (" << params.currentConf
                      << ") exceeds available matrix configuration count ("
                      << std::size(coopMatProperties) << ")." << std::endl;
            return 1;
        }

        Params::currentMatrix = coopMatProperties[params.currentConf];
        // for (const VkComponentTypeKHR availableType : ut::AvailableComponents)
        // {
        //     if (false == anyComponentOf(Params::currentMatrix, availableType))
        //     {
        //         std::ostringstream props;
        //         printVkCooperativeMatrixPropertiesKHR(Params::currentMatrix, props);
        //         std::cerr << "[ERROR] Unsupported component type "
        //                   //<< VkComponentTypeToString(match.first)
        //                   << "in matrix (" << props.str() << ")" << std::endl;
        //         return 1;
        //     }
        // }

        vtf::printVkCooperativeMatrixPropertiesKHR(Params::currentMatrix, std::cout, "Processed matrix: ");
        std::cout << std::endl;

        VkPhysicalDeviceSubgroupProperties sp{};
        sp.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        deviceGetPhysicalProperties2(ctx.device.getParam<ZPhysicalDevice>(), &sp);
        params.LANES = sp.subgroupSize;
	}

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

    uint32_t A_backBuffers = INVALID_UINT32;
    uint32_t B_backBuffers = INVALID_UINT32;
    uint32_t C_backBuffers = INVALID_UINT32;

	void genPreamble(add_ref<std::ostream> str) const {
        if (getGlobalAppFlags().compilerIndex >= 0) {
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
            str << " -DA_BACK_BUFFERS=" << A_backBuffers;
            str << " -DB_BACK_BUFFERS=" << B_backBuffers;
            str << " -DC_BACK_BUFFERS=" << C_backBuffers;
        }
        else {
            str << defineString << "RAPORT     " << raport      << nlString;
            str << defineString << "A_BUFFERS  " << A_buffers   << nlString;
            str << defineString << "B_BUFFERS  " << B_buffers   << nlString;
            str << defineString << "C_BUFFERS  " << C_buffers   << nlString;
            str << defineString << "R_BUFFER   " << R_buffer    << nlString;
            str << defineString << "A_IDENTITY " << A_identity  << nlString;
            str << defineString << "B_IDENTITY " << B_identity  << nlString;
            str << defineString << "X_INTEGERS " << X_integers  << nlString;
            str << defineString << "Y_INTEGERS " << Y_integers  << nlString;
            str << defineString << "X_ARRAY    " << X_array     << nlString;
            str << defineString << "Y_ARRAY    " << Y_array     << nlString;
            str << defineString << "A_BACK_BUFFERS  " << A_backBuffers << nlString;
            str << defineString << "B_BACK_BUFFERS  " << B_backBuffers << nlString;
            str << defineString << "C_BACK_BUFFERS  " << C_backBuffers << nlString;
        }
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
            && A_backBuffers != INVALID_UINT32
            && B_backBuffers != INVALID_UINT32
            && C_backBuffers != INVALID_UINT32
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
    add_cref<GlobalAppFlags> gf(getGlobalAppFlags());
    const Version vkVer = gf.vulkanVer < Version(1, 3) ? Version(1, 3) : gf.vulkanVer;
    const Version spvVer = gf.spirvVer < Version(1, 3) ? Version(1, 3) : gf.spirvVer;
    const char* file = [&] {
        if (params.layoutTest)
            return (params.heap || params.bindless) ? "layout_heap.comp" : "layout.comp";
        return (params.heap || params.bindless) ? "tiles_heap.comp" : "tiles.comp";
    }();
    programs.addFromFile(VK_SHADER_STAGE_COMPUTE_BIT, file, {}, preamble.str());
    programs.buildAndVerify(vkVer, spvVer, true, false, false == params.noBuildAlways);
	ZShaderModule			shader = programs.getShader(VK_SHADER_STAGE_COMPUTE_BIT);
    return { shader, ZShaderModule() };
}

struct ShaderInterface
{
    std::vector<float> A, B, C, R;
} globalShaderInterface;

Bindings declareDescriptors(add_ref<LayoutManager> lm, add_cref<PushConstant> pc, add_cref<Params> params)
{
	pc.validate();
    const auto M = params.currentMatrix.MSize;
    const auto K = params.currentMatrix.KSize;
    const auto N = params.currentMatrix.NSize;
	const auto A_elems = M * K;
	const auto B_elems = K * N;
	const auto CR_elems = M * N;

	const auto usage = ZBufferUsageStorageUniform +
		(params.heap ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);

	Bindings bindings{};

	// Always at binding 0
	ZBuffer offsets = createBuffer<uint32_t>(lm.device, 256, usage);

	ZBuffer raport = createBuffer<uint32_t>(lm.device, params.RAPORT_SIZE, usage);

    auto createTypedBuffer = [&](VkComponentTypeKHR type, uint32_t elemCount) -> ZBuffer
    {
        ZBuffer res;

        switch (type) {
        case VK_COMPONENT_TYPE_FLOAT64_KHR:
            res = createBuffer<double>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_FLOAT32_KHR:
            res = createBuffer<float>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_FLOAT16_KHR:
            res = createBuffer<Float16>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_UINT64_KHR:
            res = createBuffer<uint64_t>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_SINT64_KHR:
            res = createBuffer<int64_t>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_UINT32_KHR:
            res = createBuffer<uint32_t>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_SINT32_KHR:
            res = createBuffer<int32_t>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_UINT16_KHR:
            res = createBuffer<uint16_t>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_SINT16_KHR:
            res = createBuffer<int16_t>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_UINT8_KHR:
            res = createBuffer<uint8_t>(lm.device, elemCount, usage); break;
        case VK_COMPONENT_TYPE_SINT8_KHR:
            res = createBuffer<int8_t>(lm.device, elemCount, usage); break;
        default:
            ASSERTFALSE("Unsupported type ", VkComponentTypeToString(type));
            return res;
        }

        res.name(std::to_string(type));
        return res;
    };

	const uint32_t a_tiles = pc.tiles_m * pc.tiles_k;
	std::vector<ZBuffer> A_buffers; A_buffers.reserve(a_tiles);
    std::vector<ZBuffer> A_backBuffers; A_backBuffers.reserve(a_tiles);
	for (uint32_t a = 0; a < a_tiles; ++a)
    {
        A_buffers.push_back(createTypedBuffer(params.currentMatrix.AType, A_elems));
        A_backBuffers.push_back(createTypedBuffer(params.currentMatrix.AType, A_elems));
    }

	const uint32_t b_tiles = pc.tiles_k * pc.tiles_n;
	std::vector<ZBuffer> B_buffers; B_buffers.reserve(b_tiles);
    std::vector<ZBuffer> B_backBuffers; B_backBuffers.reserve(b_tiles);
	for (uint32_t b = 0; b < b_tiles; ++b)
    {
        B_buffers.push_back(createTypedBuffer(params.currentMatrix.BType, B_elems));
        B_backBuffers.push_back(createTypedBuffer(params.currentMatrix.BType, B_elems));
    }

	// Includes pc.tiles_k for OP_COPY
	const uint32_t c_tiles = pc.tiles_m * pc.tiles_k * pc.tiles_n;
	std::vector<ZBuffer> C_buffers; C_buffers.reserve(c_tiles);
    std::vector<ZBuffer> C_backBuffers; C_backBuffers.reserve(c_tiles);
	for (uint32_t c = 0; c < c_tiles; ++c)
    {
        C_buffers.push_back(createTypedBuffer(params.currentMatrix.CType, CR_elems));
        C_backBuffers.push_back(createTypedBuffer(params.currentMatrix.CType, CR_elems));
    }

    ZBuffer R_buffer = createTypedBuffer(params.currentMatrix.ResultType, (CR_elems * pc.tiles_m * pc.tiles_n));

    ZBuffer A_identity = createTypedBuffer(params.currentMatrix.AType, A_elems);
    ZBuffer B_identity = createTypedBuffer(params.currentMatrix.BType, B_elems);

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
    bindings.A_backBuffers = lm.addArrayBinding(240, A_backBuffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bindings.B_backBuffers = lm.addArrayBinding(260, B_backBuffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bindings.C_backBuffers = lm.addArrayBinding(280, C_backBuffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

	bindings.validate();

	return bindings;
}

namespace ut
{
/*
constexpr VkComponentTypeKHR AvailableComponents[] {
    VK_COMPONENT_TYPE_FLOAT64_KHR,
    VK_COMPONENT_TYPE_FLOAT32_KHR,
    VK_COMPONENT_TYPE_FLOAT16_KHR,
    VK_COMPONENT_TYPE_UINT64_KHR,
    VK_COMPONENT_TYPE_SINT64_KHR,
    VK_COMPONENT_TYPE_UINT32_KHR,
    VK_COMPONENT_TYPE_SINT32_KHR,
    VK_COMPONENT_TYPE_UINT16_KHR,
    VK_COMPONENT_TYPE_SINT16_KHR,
    VK_COMPONENT_TYPE_UINT8_KHR,
    VK_COMPONENT_TYPE_SINT8_KHR,
};
*/
/*
CompTypeVecVar v;
v.emplace<CTVT<double>>(
    std::vector<double>(elemCount),
    VK_COMPONENT_TYPE_FLOAT64_KHR);
// -----------------------
v.emplace<CTVT<double>>(
    std::piecewise_construct,
    std::forward_as_tuple(elemCount),
    std::forward_as_tuple(VK_COMPONENT_TYPE_FLOAT64_KHR));
// -----------------------
template <class X>
CompTypeVecVar makeCTVT(uint32_t elemCount, VkComponentTypeKHR type) {
    return CompTypeVecVar{
        std::in_place_type<CTVT<X>>,
        std::vector<X>(elemCount),
        type};
}
*/
using CompTypeVecVar = std::variant<
    std::vector<double>, std::vector<float>, std::vector<Float16>,
    std::vector<uint64_t>, std::vector<uint32_t>, std::vector<uint16_t>, std::vector<uint8_t>,
    std::vector<int64_t>, std::vector<int32_t>, std::vector<int16_t>, std::vector<int8_t>>;
CompTypeVecVar createTypedVector(VkComponentTypeKHR type, size_t elemCount)
{
    CompTypeVecVar v;

    switch (type) {
    case VK_COMPONENT_TYPE_FLOAT64_KHR:
        v.emplace<std::vector<double>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_FLOAT32_KHR:
        v.emplace<std::vector<float>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_FLOAT16_KHR:
        v.emplace<std::vector<Float16>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_UINT64_KHR:
        v.emplace<std::vector<uint64_t>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_SINT64_KHR:
        v.emplace<std::vector<int64_t>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_UINT32_KHR:
        v.emplace<std::vector<uint32_t>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_SINT32_KHR:
        v.emplace<std::vector<int32_t>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_UINT16_KHR:
        v.emplace<std::vector<uint16_t>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_SINT16_KHR:
        v.emplace<std::vector<int16_t>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_UINT8_KHR:
        v.emplace<std::vector<uint8_t>>(elemCount);
        break;
    case VK_COMPONENT_TYPE_SINT8_KHR:
        v.emplace<std::vector<int8_t>>(elemCount);
        break;
    default:
        ASSERTFALSE("Unsupported type ", VkComponentTypeToString(type));
    }

    return v;
}
void populateTypedVector(
    VkComponentTypeKHR type, size_t elemCount,
    add_cptr<float> fvalues, size_t fvalueCount,
    add_cptr<uint32_t> uivalues, size_t uivalueCount,
    add_cptr<int32_t> sivalues, size_t sivalueCount,
    float fConstValue, int32_t uiConstValue, bool useConstValue,
    size_t valueOffset,
    add_ref<LayoutManager> lm, uint32_t binding,
    add_cref<LayoutManager::BindingRW> rw,
    add_cref<Params> params)
{
    CompTypeVecVar v = createTypedVector(type, elemCount);

    auto visit = [&](auto& vec)
    {
        using VecType = std::decay_t<decltype(vec)>;
        using CompType = typename VecType::value_type;
        constexpr auto componentType = ctype_to_vk_component_type<CompType>;
        if constexpr (isFloatComponentType(componentType))
        {
            std::vector<float> data(elemCount);
            if (params.layoutTest) {
                iotav(data, -1.0f, 0.125f);
                fvalues = data.data();
                fvalueCount = elemCount;
            }
            for (size_t f = 0; f < elemCount; ++f)
                vec.at(f) = useConstValue
                    ? static_cast<CompType>(fConstValue)
                    : static_cast<CompType>(fvalues[(f + valueOffset) % fvalueCount]);
            lm.writeBinding(binding, vec, rw);
        }
        else if constexpr (isUintComponentType(componentType))
        {
            std::vector<uint32_t> data(elemCount);
            if (params.layoutTest) {
                iotav(data, 0u, 1u);
                uivalues = data.data();
                uivalueCount = elemCount;
            }
            for (size_t ui = 0; ui < elemCount; ++ui)
                vec.at(ui) = useConstValue
                    ? static_cast<CompType>(uiConstValue)
                    : static_cast<CompType>(uivalues[(ui + valueOffset) % uivalueCount]);
            lm.writeBinding(binding, vec, rw);
        }
        else
        {
            ASSERTMSG(isSintComponentType(componentType),
                      VkComponentTypeToString(type), " is not a signed integer type");
            std::vector<int> data(elemCount);
            if (params.layoutTest) {
                iotav(data, -8, 1);
                sivalues = data.data();
                sivalueCount = elemCount;
            }
            for (size_t si = 0; si < elemCount; ++si)
                vec.at(si) = useConstValue
                    ? static_cast<CompType>(uiConstValue)
                    : static_cast<CompType>(sivalues[(si + valueOffset) % sivalueCount]);
            lm.writeBinding(binding, vec, rw);
        }
    };

    std::visit(visit, v);
}
} // namespace ut

void loadTileMatrix(
    span::span<float> mat,
    add_ref<LayoutManager> lm, uint32_t binding, uint32_t index)
{
    LayoutManager::BindingRW rw{};
    rw.descriptorArrayElement = index;
    ASSERTION(index < lm.getBindingArrayElementCount(binding));
    rw.requestedElementCount = lm.getBindingElementCount(binding, index);
    ASSERTION(mat.size() == rw.requestedElementCount);

    const VkComponentTypeKHR compType = [&] {
        uint32_t compValue = 0;
        ZBuffer buffer = lm.getBindingResource<ZBuffer>(binding, index);
        const std::string_view cvComp(buffer.name());
        std::from_chars(cvComp.data(), (cvComp.data() + cvComp.size()), compValue);
        return static_cast<VkComponentTypeKHR>(compValue);
    }();
    ut::CompTypeVecVar v = ut::createTypedVector(compType, rw.requestedElementCount);

    auto visit = [&](auto& data)
    {
        using VecType = std::decay_t<decltype(data)>;
        using CompType = typename VecType::value_type;

        std::fill(mat.begin(), mat.end(), 0.0f);
        lm.readBinding(binding, data, rw);
        std::transform(data.begin(), data.end(), mat.begin(),
                       [](add_cref<CompType> f) { return static_cast<float>(f); });
    };

    std::visit(visit, v);
}

void loadTileMatrix(
    add_ref<std::vector<float>> mat,
    add_ref<LayoutManager> lm, uint32_t binding, uint32_t index)
{
    mat.resize(lm.getBindingElementCount(binding, index), 0.0f);
    loadTileMatrix(span::make_span(mat), lm, binding, index);
}

void populateDescriptors(
    add_ref<LayoutManager> lm, add_cref<Bindings> b,
    add_cref<PushConstant> pc, add_cref<Params> p,
    add_ref<ShaderInterface>)
{
    //const float fvalues[]{ +4.0f, -2.0f, +1.0f, 0.0f, -0.5f, +0.25f, -0.125f };
    const float fvalues[]{ +1.0f, 0.0f, -0.5f, +0.25f, -0.125f };
    const uint32_t uivalues[]{ 1, 2, 3, 4, 0, 5, 6, 7 };
    const int32_t sivalues[]{ +4, -2, +1, 0, -1, 2, -4 };

    const uint32_t tiles_a = lm.getBindingArrayElementCount(b.A_buffers);
    ASSERTION(pc.tiles_m * pc.tiles_k == tiles_a);
    for (uint32_t a_tile = 0; a_tile < tiles_a; ++a_tile)
    {
        const auto elems = lm.getBindingElementCount(b.A_buffers, a_tile);
        LayoutManager::BindingRW rw;
        rw.descriptorArrayElement = a_tile;
        rw.requestedElementCount = elems;
        //lm.writeBinding(b.A_buffers, A_data, rw);
        ut::populateTypedVector(p.currentMatrix.AType, elems,
            fvalues, std::size(fvalues),
            uivalues, std::size(uivalues),
            sivalues, std::size(sivalues),
            p.fConstValue, p.uiConstValue, false,
            (a_tile + 1),
            lm, b.A_buffers, rw, p);
    }

    const uint32_t tiles_b = lm.getBindingArrayElementCount(b.B_buffers);
    ASSERTION(pc.tiles_k * pc.tiles_n == tiles_b);
    for (uint32_t b_tile = 0; b_tile < tiles_b; ++b_tile)
    {
        const auto elems = lm.getBindingElementCount(b.B_buffers, b_tile);
        // std::vector<Float16> B_data(elems);
        // for (uint32_t bb = 0; bb < elems; ++bb)
        // 	B_data[bb] = Float16(values[(bb + b_tile + 2) % std::size(values)]);
        LayoutManager::BindingRW rw;
        rw.descriptorArrayElement = b_tile;
        rw.requestedElementCount = elems;
        //lm.writeBinding(b.B_buffers, B_data, rw);
        ut::populateTypedVector(p.currentMatrix.BType, elems,
            fvalues, std::size(fvalues),
            uivalues, std::size(uivalues),
            sivalues, std::size(sivalues),
            p.fConstValue, p.uiConstValue, false,
            (b_tile + 2),
            lm, b.B_buffers, rw, p);
    }

    {
        const auto elems = lm.getBindingElementCount(b.C_buffers);
        //std::vector<Float16> C_data(elems, Float16(0.0f));
        const uint32_t tiles_c = lm.getBindingArrayElementCount(b.C_buffers);
        ASSERTION(pc.tiles_m * pc.tiles_k * pc.tiles_n == tiles_c);
        for (uint32_t c_tile = 0; c_tile < tiles_c; ++c_tile)
        {
            LayoutManager::BindingRW rw;
            rw.descriptorArrayElement = c_tile;
            rw.requestedElementCount = elems;
            //lm.writeBinding(b.C_buffers, C_data, rw);
            ut::populateTypedVector(p.currentMatrix.CType, elems,
                fvalues, std::size(fvalues),
                uivalues, std::size(uivalues),
                sivalues, std::size(sivalues),
                p.fConstValue, p.uiConstValue, (false == p.layoutTest),
                (c_tile + 3),
                lm, b.C_buffers, rw, p);
        }
    }

    {
        const auto identityA32 = naive_matrix::makeIdentityMatrix(
            p.currentMatrix.MSize, p.currentMatrix.KSize, p.diag);
        std::vector<Float16> identityA16(identityA32.size());
        std::transform(identityA32.begin(), identityA32.end(), identityA16.begin(),
            [](float x) { return Float16(x); });
        lm.writeBinding(b.A_identity, identityA16);
    }

    {
        const auto identityB32 = naive_matrix::makeIdentityMatrix(
            p.currentMatrix.KSize, p.currentMatrix.NSize, p.diag);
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

uint32_t testCopyMatrices(
	add_ref<LayoutManager> lm, add_cref<Bindings> b,
	add_cref<PushConstant> pc, add_cref<Params> p)
{
	using Mat = std::vector<float>;
	using namespace naive_matrix;
	std::tuple<size_t, size_t, size_t> diff{};

	Mat identA, identB;
    loadTileMatrix(identA, lm, b.A_identity, 0);
    loadTileMatrix(identB, lm, b.B_identity, 0);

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
                loadTileMatrix(C, lm, b.C_buffers, c_index);

				if (((m + n) % 2) == 0)
				{
					Mat A;
					const uint32_t a_index = m * pc.tiles_k + k;
                    loadTileMatrix(A, lm, b.A_buffers, a_index);
                    X = mulMatrices(A, identB, p.currentMatrix.KSize);
				}
				else
				{
					Mat B;
					const uint32_t b_index = k * pc.tiles_n + n;
                    loadTileMatrix(B, lm, b.B_buffers, b_index);
                    X = mulMatrices(identA, B, p.currentMatrix.KSize);
				}

                diff = diffMatrices(C, X, p.currentMatrix.KSize);
				std::cout << "Diff: " << std::get<0>(diff) << ", " << std::get<1>(diff) << ", " << std::get<2>(diff) << std::endl;
				diff_accumulator += std::get<0>(diff);
			}
		}
	}

	return static_cast<uint32_t>(diff_accumulator);
}

bool wantToPrint(uint32_t matrix012, add_cref<Params> p, uint32_t printRow, uint32_t printCol)
{
    if (matrix012 == 0) {
        if (!(printRow == make_unsigned(p.printMatrixA.y()) && printCol == make_unsigned(p.printMatrixA.x())))
            return false;
    }
    else if (matrix012 == 1) {
        if (!(printRow == make_unsigned(p.printMatrixB.y()) && printCol == make_unsigned(p.printMatrixB.x())))
            return false;
    }
    else if (matrix012 == 2) {
        if (!(printRow == make_unsigned(p.printMatrixC.y()) && printCol == make_unsigned(p.printMatrixC.x())))
            return false;
    }
    else return false;
    return true;
}

void printMatrix(
    uint32_t matrix, add_cptr<char> header,
    add_cref<std::vector<float>> data, add_cref<Params> p,
    uint32_t printRow, uint32_t printCol, add_ref<std::ostream> str, bool changeDims = false)
{
    if (!wantToPrint(matrix, p, printRow, printCol))
        return;

    const uint32_t maxRows = matrix == 0 ? p.currentMatrix.MSize
                                           : matrix == 1 ? p.currentMatrix.KSize
                                                : matrix == 2 ? p.currentMatrix.MSize : 0;
    const uint32_t maxCols = matrix == 0 ? p.currentMatrix.KSize
                             : matrix == 1 ? p.currentMatrix.NSize
                             : matrix == 2 ? p.currentMatrix.NSize : 0;
    if (maxRows == 0 || maxCols == 0) return;

    PrettyPrinter pp;
    uint32_t rows = changeDims ? maxCols : maxRows;
    uint32_t cols = changeDims ? maxRows : maxCols;
    for (uint32_t r = 0; r < rows; ++r)
    {
        for (uint32_t c = 0; c < cols; ++c)
        {
            pp.getCursor(c) << data.at(r * cols + c) << std::endl;
        }
    }

    if (header) str << header;
    pp.merge(str, 1);
}

int verifyDescriptorsTilesTests(
	add_ref<LayoutManager> lm, add_cref<Bindings> b,
	add_cref<PushConstant> pc, add_cref<Params> p)
{
	if (p.isCopy)
	{
		return (int)testCopyMatrices(lm, b, pc, p);
	}

    uint32_t matchesCount = 0;
	using Mat = std::vector<float>;

    const float cInitValue =
        isFloatComponentType(p.currentMatrix.CType)
        ? p.fConstValue : float(p.uiConstValue);

    const uint32_t MSize = p.currentMatrix.MSize;
    const uint32_t KSize = p.currentMatrix.KSize;
    const uint32_t NSize = p.currentMatrix.NSize;

    Mat A(pc.tiles_m * pc.tiles_k * MSize * KSize);
    Mat B(pc.tiles_k * pc.tiles_n * KSize * NSize);
    Mat C(pc.tiles_m * pc.tiles_n * MSize * NSize);
    Mat backC(pc.tiles_m * pc.tiles_n * MSize * NSize);

	for (uint32_t m = 0; m < pc.tiles_m; ++m)
	{
		for (uint32_t n = 0; n < pc.tiles_n; ++n)
		{
            Mat sumC(MSize * NSize, cInitValue);

			for (uint32_t k = 0; k < pc.tiles_k; ++k)
			{
				Mat tileA, tileB;
                if (p.layout == cooperativeMatrixLayoutRowMajor)
                {
                    {
                        const uint32_t a_index = m * pc.tiles_k + k;
                        loadTileMatrix(tileA, lm, b.A_buffers, a_index);
                        naive_matrix::setTileMatrix<float>(
                            A, (pc.tiles_k * KSize), m, k, MSize, KSize, tileA);
                        printMatrix(0, "Matrix (row-major) A:\n", tileA, p, m, k, std::cout);
                    }
                    {
                        const uint32_t b_index = k * pc.tiles_n + n;
                        loadTileMatrix(tileB, lm, b.B_buffers, b_index);
                        naive_matrix::setTileMatrix<float>(
                            B, (pc.tiles_n * NSize), k, n, KSize, NSize, tileB);
                        printMatrix(1, "Matrix (row-major) B:\n", tileB, p, k, n, std::cout);
                    }
                }
                else
                {
                    {
                        const uint32_t a_index = k * pc.tiles_m + m;
                        loadTileMatrix(tileA, lm, b.A_buffers, a_index);
                        naive_matrix::setTileMatrix<float>(
                            A, (pc.tiles_m * MSize), k, m, KSize, MSize, tileA);
                        printMatrix(0, "Matrix (col-major) A:\n", tileA, p, m, k, std::cout);
                        tileA = naive_matrix::rearrangeMatrix(tileA, MSize, KSize, true);
                    }
                    {
                        const uint32_t b_index = n * pc.tiles_k + k;
                        loadTileMatrix(tileB, lm, b.B_buffers, b_index);
                        naive_matrix::setTileMatrix<float>(
                            B, (pc.tiles_k * KSize), n, k, NSize, KSize, tileB);
                        printMatrix(1, "Matrix (col-major) B:\n", tileB, p, k, n, std::cout);
                        tileB = naive_matrix::rearrangeMatrix(tileB, KSize, NSize, true);
                    }
                }

                Mat tmpC = naive_matrix::mulMatrices(tileA, tileB, KSize);
                printMatrix(2, "Matrix A*B:\n", tmpC, p, m, n, std::cout);
				sumC = naive_matrix::addMatrices(sumC, tmpC);
                printMatrix(2, "Matrix Accumulated C:\n", sumC, p, m, n, std::cout);
			}

			Mat tileC;
            if (p.layout == cooperativeMatrixLayoutRowMajor)
			{
				const uint32_t c_index = m * pc.tiles_n + n;

                loadTileMatrix(tileC, lm, b.C_backBuffers, c_index);
                naive_matrix::setTileMatrix<float>(
                    backC, (pc.tiles_n * NSize), m, n, MSize, NSize, tileC);

                loadTileMatrix(tileC, lm, b.C_buffers, c_index);
                naive_matrix::setTileMatrix<float>(
                    C, (pc.tiles_n * NSize), m, n, MSize, NSize, tileC);
                printMatrix(2, "Matrix (row-major) C:\n", tileC, p, m, n, std::cout);
			}
            else
            {
                const uint32_t c_index = n * pc.tiles_m + m;

                loadTileMatrix(tileC, lm, b.C_backBuffers, c_index);
                naive_matrix::setTileMatrix<float>(
                    backC, pc.tiles_m * MSize, n, m, NSize, MSize, tileC);

                loadTileMatrix(tileC, lm, b.C_buffers, c_index);
                naive_matrix::setTileMatrix<float>(
                    C, pc.tiles_m * MSize, n, m, NSize, MSize, tileC);
                printMatrix(2, "Matrix (col-major) C:\n", tileC, p, m, n, std::cout);
                tileC = naive_matrix::rearrangeMatrix(tileC, MSize, NSize, true);
            }

            const auto tileDiff = naive_matrix::diffMatrices(sumC, tileC, NSize);
            matchesCount = matchesCount + (std::get<0>(tileDiff) ? 0 : 1);
            std::cout << "Partial Diff: " << std::get<0>(tileDiff) << ", "
                << std::get<1>(tileDiff) << ", "
                << std::get<2>(tileDiff) << std::endl;
		}
	}

	Mat R;
    loadTileMatrix(R, lm, b.R_buffer, 0);
    if (p.layout == cooperativeMatrixLayoutColumnMajor)
    {
        backC = naive_matrix::rearrangeMatrix(backC, (pc.tiles_m * MSize), (pc.tiles_n * NSize), true);
        A = naive_matrix::rearrangeMatrix(A, (pc.tiles_m * MSize), (pc.tiles_k * KSize), true);
        B = naive_matrix::rearrangeMatrix(B, (pc.tiles_k * KSize), (pc.tiles_n * NSize), true);

        C = naive_matrix::rearrangeMatrix(C, (pc.tiles_m * MSize), (pc.tiles_n * NSize), true);
        R = naive_matrix::rearrangeMatrix(R, (pc.tiles_m * MSize), (pc.tiles_n * NSize), true);
    }

    const auto rcDiff = naive_matrix::diffMatrices(R, C, pc.tiles_n * NSize);
    matchesCount = matchesCount + (std::get<0>(rcDiff) ? 0 : 1);
    std::cout << "DiffRC: " << std::get<0>(rcDiff) << ", " << std::get<1>(rcDiff) << ", " << std::get<2>(rcDiff) << std::endl;

    Mat Result = naive_matrix::addMatrices(naive_matrix::mulMatrices(A, B, (pc.tiles_k * KSize)), backC);
    const auto mulDiff = naive_matrix::diffMatrices(R, Result, pc.tiles_n * NSize);
    matchesCount = matchesCount + (std::get<0>(mulDiff) ? 0 : 1);
    std::cout << "DiffMul: " << std::get<0>(mulDiff) << ", " << std::get<1>(mulDiff) << ", " << std::get<2>(mulDiff) << std::endl;
    Mat tileR, tileResult;
    naive_matrix::getTileMatrix<float>(R, (pc.tiles_n* NSize), 0, 0, MSize, NSize, tileR);
    naive_matrix::getTileMatrix<float>(Result, (pc.tiles_n* NSize), 0, 0, MSize, NSize, tileResult);
    if (wantToPrint(2, p, 0, 0))
    {
        printMatrix(2, "Matrix R from shader:\n", tileR, p, 0, 0, std::cout);
        printMatrix(2, "Matrix Result from host:\n", tileResult, p, 0, 0, std::cout);
    }

    return !(p.tiles_m * p.tiles_n + 2 == matchesCount);
}

int verifyDescriptorsLayoutTests(
    add_ref<LayoutManager> lm, add_cref<Bindings> b,
    add_cref<PushConstant> pc, add_cref<Params> p)
{
    uint32_t matchesCount = 0;
    using Mat = std::vector<float>;

    const uint32_t MSize = p.currentMatrix.MSize;
    const uint32_t KSize = p.currentMatrix.KSize;
    const uint32_t NSize = p.currentMatrix.NSize;

    const uint32_t ATileCount = pc.tiles_m * pc.tiles_k;
    const uint32_t BTileCount = pc.tiles_k * pc.tiles_n;
    const uint32_t CTileCount = pc.tiles_m * pc.tiles_n;

    const uint32_t ASize = MSize * KSize;
    const uint32_t BSize = KSize * NSize;
    const uint32_t CSize = MSize * NSize;

    Mat A(ATileCount * ASize, 999.0f);
    Mat B(BTileCount * BSize, 999.0f);
    Mat C(CTileCount * CSize, 999.0f);

    for (uint32_t m = 0; m < pc.tiles_m; ++m)
    {
        for (uint32_t n = 0; n < pc.tiles_n; ++n)
        {
            for (uint32_t k = 0; k < pc.tiles_k; ++k)
            {
                // Matrix A
                {
                    const uint32_t idx = m * pc.tiles_k + k;

                    Mat tile; //  (MSize * KSize);
                    loadTileMatrix(tile, lm, b.A_backBuffers, idx);
                    ASSERTION(std::size(tile) == ASize);

                    tile = naive_matrix::rearrangeMatrix(tile, MSize, KSize,
                        (p.layout == cooperativeMatrixLayoutColumnMajor));

                    naive_matrix::setTileMatrix<float>(A, (pc.tiles_k * KSize), m, k, MSize, KSize, tile);
                }

                // Matrix B
                {
                    const uint32_t idx = k * pc.tiles_n + n;

                    Mat tile; //  (KSize * NSize);
                    loadTileMatrix(tile, lm, b.B_backBuffers, idx);
                    ASSERTION(std::size(tile) == BSize);

                    tile = naive_matrix::rearrangeMatrix(tile, KSize, NSize,
                        (p.layout == cooperativeMatrixLayoutRowMajor));

                    naive_matrix::setTileMatrix<float>(B, (pc.tiles_n * NSize), k, n, KSize, NSize, tile);
                }

                // Matrix C
                {
                    Mat tile; //  (MSize * NSize);

                    if (p.layout == cooperativeMatrixLayoutColumnMajor)
                    {
                        const uint32_t idx = n * pc.tiles_m + m;
                        loadTileMatrix(tile, lm, b.C_buffers, idx);
                        ASSERTION(std::size(tile) == CSize);
                        tile = naive_matrix::rearrangeMatrix(tile, MSize, NSize, true);
                        naive_matrix::setTileMatrix<float>(C, (pc.tiles_n * NSize), m, n, MSize, NSize, tile);
                    }                        
                    else
                    {
                        const uint32_t idx = m * pc.tiles_n + n;
                        loadTileMatrix(tile, lm, b.C_buffers, idx);
                        ASSERTION(std::size(tile) == CSize);
                        naive_matrix::setTileMatrix<float>(C, (pc.tiles_n * NSize), m, n, MSize, NSize, tile);
                    }
                }
            }
        }
    }

    Mat R(CTileCount * CSize, 999.0f);
    loadTileMatrix(R, lm, b.R_buffer, 0);
    ASSERTION(std::size(R) == CTileCount * CSize);
    if (p.layout == cooperativeMatrixLayoutColumnMajor)
    {
        //R = naive_matrix::transposeMatrix(R, (pc.tiles_n * NSize), (pc.tiles_m * MSize));
        R = naive_matrix::rearrangeMatrix(R, (pc.tiles_m * MSize), (pc.tiles_n * NSize), true);
    }

    uint32_t mustpass = 3;

    for (uint32_t m = 0; m < pc.tiles_m; ++m)
    {
        for (uint32_t n = 0; n < pc.tiles_n; ++n)
        {
            for (uint32_t k = 0; k < pc.tiles_k; ++k)
            {
                // Matrix A
                {
                    Mat tileA, preA;
                    const uint32_t a_index = m * pc.tiles_k + k;

                    naive_matrix::getTileMatrix<float>(A, (pc.tiles_k * KSize), m, k, MSize, KSize, preA);
                    printMatrix(0, "Preserved Matrix A:\n", preA, p, m, k, std::cout);

                    loadTileMatrix(tileA, lm, b.A_buffers, a_index);
                    printMatrix(0, "From Shader Matrix A:\n", tileA, p, m, k, std::cout);

                    matchesCount = matchesCount +
                        (naive_matrix::sameMatrices(tileA, preA, KSize) ? 1 : 0);
                }

                // Matrix B
                {
                    Mat tileB, preB;
                    const uint32_t b_index = k * pc.tiles_n + n;

                    naive_matrix::getTileMatrix<float>(B, (pc.tiles_n * NSize), k, n, KSize, NSize, preB);
                    printMatrix(1, "Preserved Matrix B:\n", preB, p, k, n, std::cout);

                    loadTileMatrix(tileB, lm, b.B_buffers, b_index);
                    printMatrix(1, "From Shader Matrix B:\n", tileB, p, k, n, std::cout);

                    matchesCount = matchesCount +
                        (naive_matrix::sameMatrices(tileB, preB, NSize) ? 1 : 0);
                }

                // Matrix C/R                
                {
                    Mat tileC, tileR;
                    const uint32_t c_index = m * pc.tiles_n + n;

                    naive_matrix::getTileMatrix<float>(C, (pc.tiles_n * NSize), m, n, MSize, NSize, tileC);
                    printMatrix(2, "Preserved Matrix C:\n", tileC, p, m, n, std::cout);

                    naive_matrix::getTileMatrix<float>(R, (pc.tiles_n * NSize), m, n, MSize, NSize, tileR);
                    printMatrix(2, "From Shader Matrix R:\n", tileR, p, m, n, std::cout);

                    matchesCount = matchesCount +
                        (naive_matrix::sameMatrices(tileC, tileR, NSize) ? 1 : 0);
                }
            }
        }
    }

    matchesCount = matchesCount +
        (naive_matrix::sameMatrices(C, R, (pc.tiles_n * NSize)) ? 1 : 0);

    return !((pc.tiles_m * pc.tiles_k * pc.tiles_n) * mustpass + 1 == matchesCount);
}

void printRaport(add_ref<LayoutManager> lm, add_cref<Bindings> b, add_cref<Params> p)
{
    const std::string_view commaString(", ");
	std::vector<uint32_t> raportData;
	lm.readBinding(b.raport, raportData);
    std::cout << "Jarek zegarek " << std::endl
        << "LANES:" << raportData[0] << commaString
        << "M:" << raportData[1] << commaString
        << "K:" << raportData[2] << commaString
        << "N:" << raportData[3] << std::endl
        << "tiles_m:" << raportData[4] << commaString
        << "tiles_k:" << raportData[5] << commaString
        << "tiles_n:" << raportData[6] << std::endl
        << "gl_NumWorkGroups.x:" << raportData[7] << commaString
        << "gl_NumWorkGroups.y:" << raportData[8] << commaString
        << "gl_NumWorkGroups.z:" << raportData[9] << std::endl
        << "gl_WorkGroupSize.x:" << raportData[10] << commaString
        << "gl_WorkGroupSize.y:" << raportData[11] << commaString
        << "gl_WorkGroupSize.z:" << raportData[12] << std::endl
        << "A_buffers[0].data.length():" << raportData[13] << commaString
        << "B_buffers[0].data.length():" << raportData[14] << commaString
        << "C_buffers[0].data.length():" << raportData[15] << commaString
        << "R_buffer.data.length():" << raportData[16] << std::endl
        << "RAPORT_SIZE:" << raportData[17] << commaString
        << "A_SIZE:" << raportData[18] << commaString
        << "B_SIZE:" << raportData[19] << commaString
        << "C_SIZE:" << raportData[20] << commaString
        << "R_SIZE:" << raportData[21] << std::endl
        << "A_LENGTH:" << raportData[22] << commaString
        << "B_LENGTH:" << raportData[23] << commaString
        << "C_LENGTH:" << raportData[24] << std::endl
        << "isCopy:" << raportData[25] << commaString
        << "useSharedMem:" << raportData[26] << std::endl
        << "gl_CooperativeMatrixLayoutRowMajor:" << raportData[27] << std::endl
        << "gl_CooperativeMatrixLayoutColumnMajor:" << raportData[28] << std::endl
        << "inputMatrixLayout:" << raportData[29] << commaString
        << "opositeMatrixLayout:" << raportData[30];

	if (p.heap)
	{
		std::cout << std::endl
			<< "offsets[RAPORT]:" << raportData[40] << commaString
			<< "offsets[A_BUFFERS]:" << raportData[41] << commaString
			<< "offsets[B_BUFFERS]:" << raportData[42] << commaString
			<< "offsets[C_BUFFERS]:" << raportData[43] << commaString
			<< "offsets[R_BUFFER]:" << raportData[44] << std::endl
			<< "offsets[A_IDENTITY]:" << raportData[45] << commaString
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

void executeHeapPipeline(add_ref<LayoutManager> lm, add_cref<Bindings> b,
                         ZCommandPool cmdPool, ZPipeline pipeline, add_cref<PushConstant> pc)
{
	std::cout << "Execute " << __func__ << "(...)" << std::endl;
	ZBuffer	heap = lm.createDescriptorHeap();
	const std::vector<LayoutManager::HeapOffset> offsets = lm.getDescriptorHeapOffsets();
    std::vector<uint32_t> bindings(lm.getBindingElementCount(b.offsets));
	for (add_cref< LayoutManager::HeapOffset> o : offsets)
	{
		std::cout << o << std::endl;
		bindings[o.binding] = o.offset;
	}
    lm.writeBinding(b.offsets, bindings);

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
    const auto M = params.currentMatrix.MSize;
    const auto K = params.currentMatrix.KSize;
    const auto N = params.currentMatrix.NSize;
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
         if (getGlobalAppFlags().compilerIndex >= 0) {
            os << " -DMKN_BINDING=" << mkn_binding;
            os << " -DSRC_BINDING=" << src_binding;
            os << " -DDST_BINDING=" << dst_binding;
         }
         else {
             os << defineString << "MKN_BINDING " << mkn_binding << nlString;
             os << defineString << "SRC_BINDING " << src_binding << nlString;
             os << defineString << "DST_BINDING " << dst_binding << nlString;
         }
        return os.str();
    }();
}

TriLogicInt executeTest(add_ref<VulkanContext> ctx, add_cref<Params> params)
{
    const auto M = params.currentMatrix.MSize;
    const auto K = params.currentMatrix.KSize;
    const auto N = params.currentMatrix.NSize;
	//const auto A_elems = M * K;
	//const auto B_elems = K * N;
	//const auto CR_elems = M * N;
	ZSpecEntry<uint32_t> entryM(M, 11);
	ZSpecEntry<uint32_t> entryK(K, 13);
	ZSpecEntry<uint32_t> entryN(N, 17);
	ZSpecEntry<uint32_t> entryLANES(params.LANES, 19);
	ZSpecEntry<uint32_t> entryOP_MASK(params.opMask.get(), 23);
    ZSpecEntry<uint32_t> entryLayout((params.layout != 0 ? 1 : 0), 29);
    ZSpecializationInfo specInfo(entryM, entryK, entryN, entryLANES, entryOP_MASK, entryLayout);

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

	populateDescriptors(lm, bindings, pc, params, globalShaderInterface);

	if (params.heap)
        executeHeapPipeline(lm, bindings, cmdPool, pipeline, pc);
	else
		executeSetPipeline(cmdPool, pipeline, pc);

	printRaport(lm, bindings, params);

	std::cout << std::endl;

	const auto res = params.layoutTest
        ? verifyDescriptorsLayoutTests(lm, bindings, pc, params)
        : verifyDescriptorsTilesTests(lm, bindings, pc, params);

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
