#include "accelerationStructHeapTests.hpp"
#include "vtfBacktrace.hpp"
#include "vtfContext.hpp"
#include "vtfDSBMgr.hpp"
#include "vtfRTLayoutManager.hpp"
#include "vtfRTTypes.hpp"
#include "vtfZCommandBuffer.hpp"
#include "vtfCommandLine.hpp"
//#include "vtfZUtils.hpp"
#include "vtfIotaUtils.hpp"
#include "vtfStructUtils.hpp"

namespace
{

using namespace vtf;

struct Params
{
    add_cref<std::string> assets;
    Params(add_cref<std::string> assets_) : assets(assets_) {}
    bool set = false;
    bool heap = false;
    bool bindless = false;
    bool dontBuildAlways = false;
    bool dontExcludeAses = false;
    bool swapAddress = false;
    bool replaceAsHandle = false;
    static OptionParser<Params> getParser(add_ref<Params>);
};
constexpr Option optionSet{ "--set", 0 };
constexpr Option optionHeap{ "--heap", 0 };
constexpr Option optionBindless{ "--bindless", 0 };
constexpr Option optionDontBuildAlways{ "--dont-build-always", 0 };
constexpr Option optionDontExcludeAses{ "--dont-exclude-ases", 0 };
constexpr Option optionSwapAddress{ "--swap-address", 0 };
constexpr Option optionReplaceAsHandle{ "--replace-as-handle", 0 };
OptionParser<Params> Params::getParser(add_ref<Params> p)
{
    OptionParser<Params> op(p);
    op.addOption(&Params::set, optionSet,
                 "Enable classic descriptor set tests.", { p.set });
    op.addOption(&Params::heap, optionHeap,
                 "Enable descriptor heap tests in descriptor set mode.", { p.heap });
    const std::string bindlessDescription =
        "Enable bindless (unmapped) mode in heap tests. "
        "Implies " + std::string(optionHeap.name) + ". Ignores " + std::string(optionSet.name) + ".";
    op.addOption(&Params::bindless, optionBindless,
                 bindlessDescription.c_str(), { p.bindless });
    op.addOption(&Params::dontBuildAlways, optionDontBuildAlways,
                 "Prevents the building shaders every time application is run.", { p.dontBuildAlways });
    op.addOption(&Params::swapAddress, optionSwapAddress, "Enable swap address.", { p.swapAddress });
    op.addOption(&Params::replaceAsHandle, optionReplaceAsHandle, "Enable AS handle", { p.replaceAsHandle });
    const std::string dontExcludeAsesDescription =
        "Don't exclude acceleration structures from mapping. "
        "This option makes a sense with" + std::string(optionBindless.name) +
        "If set, all acceleration structures are not mapped";
    op.addOption(&Params::dontExcludeAses, optionDontExcludeAses,
                 dontExcludeAsesDescription, { p.dontExcludeAses });
    return op;
}

TriLogicInt runSetTest (add_ref<VulkanContext> ctx, add_cref<Params> params);
TriLogicInt runHeapTest (add_ref<VulkanContext> ctx, add_cref<Params> params);

TriLogicInt prepareTest (add_cref<TestRecord> record, add_ref<CommandLine> cmdLine)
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

    if (params.heap) {
        params.set = false;
    }

    if (params.bindless) {
        params.heap = true;
        params.set = false;
    }

    auto onEnablingFeatures = [&](add_ref<DeviceCaps> caps)
    {
        auto r0 = &VkPhysicalDeviceVulkan12Features::descriptorIndexing;
        caps.addUpdateFeatureIf(r0).checkSupported("descriptorIndexing");
        caps.addExtension(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME);

        auto r1 = &VkPhysicalDeviceVulkan12Features::shaderUniformBufferArrayNonUniformIndexing;
        caps.addUpdateFeatureIf(r1).checkSupported("shaderUniformBufferArrayNonUniformIndexing");

        auto r2 = &VkPhysicalDeviceVulkan12Features::shaderStorageBufferArrayNonUniformIndexing;
        caps.addUpdateFeatureIf(r2).checkSupported("shaderStorageBufferArrayNonUniformIndexing");

        auto r3 = &VkPhysicalDeviceVulkan12Features::shaderUniformTexelBufferArrayDynamicIndexing;
        caps.addUpdateFeatureIf(r3).checkSupported("shaderUniformTexelBufferArrayDynamicIndexing");

        auto r4 = &VkPhysicalDeviceVulkan12Features::shaderStorageTexelBufferArrayDynamicIndexing;
        caps.addUpdateFeatureIf(r4).checkSupported("shaderStorageTexelBufferArrayDynamicIndexing");

        auto r6 = &VkPhysicalDeviceSynchronization2Features::synchronization2;
        caps.addUpdateFeatureIf(r6).checkSupported("synchronization2");

        if (params.heap) {
            // &VkPhysicalDeviceBufferDeviceAddressFeatures::bufferDeviceAddress;
            auto r10 = &VkPhysicalDeviceVulkan12Features::bufferDeviceAddress;
            caps.addUpdateFeatureIf(r10).checkSupported("bufferDeviceAddress");
            caps.addExtension(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME);

            auto r11 = &VkPhysicalDeviceDescriptorHeapFeaturesEXT::descriptorHeap;
            caps.addUpdateFeatureIf(r11).checkSupported("descriptorHeap");
            caps.addExtension(VK_EXT_DESCRIPTOR_HEAP_EXTENSION_NAME).checkSupported();

            auto r12 = &VkPhysicalDeviceMaintenance5Features::maintenance5;
            caps.addUpdateFeatureIf(r12).checkSupported("maintenance5");
            caps.addExtension(VK_KHR_MAINTENANCE_5_EXTENSION_NAME).checkSupported();

            caps.addExtension(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME).checkSupported();
        }

        if (params.bindless)
        {
            auto r20 = &VkPhysicalDeviceShaderUntypedPointersFeaturesKHR::shaderUntypedPointers;
            caps.addUpdateFeatureIf(r20).checkSupported("shaderUntypedPointers");
            caps.addExtension(VK_KHR_SHADER_UNTYPED_POINTERS_EXTENSION_NAME);
        }

        onEnablingRayTracingFeatures(caps);
    };

    auto printPhysicalDevice = [](ZDevice device)
    {
        const auto p = deviceGetPhysicalProperties(device);
        ::vtf::printPhysicalDevice(p, std::cout);
    };

    VulkanContext ctx(record.name, gf.layers, {}, {}, onEnablingFeatures, Version(1, 2), gf.debugPrintfEnabled);
    printPhysicalDevice(ctx.device);
    return params.heap ? runHeapTest(ctx, params) : runSetTest(ctx, params);
}

using SBTShaderGroup = RTShaderCollection::SBTShaderGroup;
std::vector<ZShaderModule> genRayTracingShaders(
    ZDevice device, add_cref<Params> params, SBTShaderGroup group, SBTShaderGroup hitGroup)
{
    RTShaderCollection coll(device, params.assets);

    const std::string prefix = params.set ? "set" : params.bindless ? "heap" : "set";
    const std::string rgen  = prefix + ".rgen";
    const std::string rchit = prefix + ".rchit";
    const std::string rmiss = prefix + ".rmiss";

    coll.addFromFile(group, VK_SHADER_STAGE_RAYGEN_BIT_KHR, rgen);
    coll.addFromFile(group, hitGroup, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, rchit);
    coll.addFromFile(group, VK_SHADER_STAGE_MISS_BIT_KHR, rmiss);

    coll.buildAndVerify(Version(1, 4), Version(1, 4), true, true, (false == params.dontBuildAlways));

    return coll.getAllShaders();
}

template<class Cnt> void printData(const char* header,
               const Cnt& data, uint32_t count = INVALID_UINT32,
               bool newLineSeparator = false)
{
    std::cout << (header ? header : "");
    for (uint32_t i = 0; i < data.size() && i < count; ++i)
    {
        add_cref<collection_element_t<Cnt>> k = data[i];
        if (newLineSeparator)
            std::cout << "\n    [" << i << "]: " << k;
        else
            std::cout << ' ' << k;
    }
    std::cout << std::endl;
}

template<class CntA, class CntB> bool compareData(const CntA& a, const CntB& b, size_t& mismatchPos)
{
    ASSERTMSG((a.size() == b.size()), "Different sizes: ", a.size(), " and ", b.size());
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i]) {
            mismatchPos = i;
            return false;
        }
    return true;
}

template<class CntA, class CntB, class Comparer> [[maybe_unused]] bool
compareData(const std::vector<CntA>& a, const std::vector<CntB>& b, size_t& mismatchPos, Comparer && cmp)
{
    ASSERTMSG((a.size() == b.size()), "Different sizes: ", a.size(), " and ", b.size());
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (false == cmp(a[i], b[i])) {
            mismatchPos = i;
            return false;
        }
    }
    return true;
}

struct Bindings
{
    uint32_t tlas1;
    uint32_t tlas1_dataIn;
    uint32_t tlas1_dataOut;

    static constexpr uint32_t tlas1_data_seed = 17;
    static constexpr uint32_t tlas1_data_seed_step = 3;

    Bindings ()
        : tlas1         (INVALID_UINT32)
        , tlas1_dataIn  (INVALID_UINT32)
        , tlas1_dataOut (INVALID_UINT32) { }
    void print (add_cptr<char> header, add_ref<std::ostream> str, add_ref<LayoutManager> lm, bool sorted = false) const;

    struct FieldDesc {
        uint32_t Bindings::* field;
        uint32_t        layout;
        add_cptr<char> name;
    };
    static constexpr FieldDesc fields[]{
        { &Bindings::tlas1,             0, "tlas1" }
        , { &Bindings::tlas1_dataIn,    1, "tlas1_dataIn" }
        , { &Bindings::tlas1_dataOut,   2, "tlas1_dataOut" }
    };
    [[maybe_unused]] static constexpr std::size_t fieldCount = std::size(fields);
    [[maybe_unused]] static constexpr std::size_t fieldsSize = fieldCount * sizeof(uint32_t);

    struct HeapBindings
    {
        add_cref<Bindings> bindings;

        struct OffsetInfo
        {
            uint32_t binding;
            uint32_t layout;
            uint32_t offset;
            uint32_t descriptorCount;
        };

        std::array<OffsetInfo, fieldCount> data;
        friend add_ref<std::ostream> operator<<(add_ref<std::ostream> str, add_cref<OffsetInfo> offset)
        {
            return str << "{ binding: " << offset.binding
                       << ", layout: " << offset.layout
                       << ", offset: " << offset.offset
                       << ", descriptorCount: " << offset.descriptorCount << " }";
        }
        HeapBindings(add_cref<Bindings> parent) : bindings(parent) {}
        void print(add_cptr<char> header, add_ref<std::ostream> str) const;

        struct Offsets
        {
            Offsets(add_cref<std::vector<LayoutManager::HeapOffset>>, add_cref<Bindings>);
            uint32_t data[fieldCount];
            void print(add_cptr<char> header, add_ref<std::ostream> str) const;
            static constexpr std::size_t Size = sizeof(data);
        };
        Offsets getOffsets(add_cref<std::vector<LayoutManager::HeapOffset>> offsets) const {
            return Offsets(offsets, bindings);
        }
    };
    HeapBindings getHeapBindings(LayoutManager& lm) const;
};
void Bindings::print (add_cptr<char> header, add_ref<std::ostream> str, add_ref<LayoutManager> lm, bool sorted) const
{
    std::array<uint32_t, fieldCount> indices;
    std::iota(indices.begin(), indices.end(), 0u);

    if (sorted) {
        std::sort(indices.begin(), indices.end(),
                  [this](uint32_t a, uint32_t b) noexcept {
                      return this->*fields[a].field < this->*fields[b].field;
                  });
    }

    std::size_t maxLength = 0;
    for (const auto& f : fields) {
        maxLength = std::max(maxLength, std::string_view(f.name).size());
    }

    str << (header ? header : "") << "struct Bindings {\n";
    for (uint32_t idx : indices) {
        add_cref<FieldDesc> field = fields[idx];
        const uint32_t binding = this->*field.field;
        const uint32_t descriptorCount = binding == INVALID_UINT32 ? 0 : lm.getBindingArrayElementCount(binding);

        str << "  " << std::setw(static_cast<int>(maxLength)) << field.name
            << ": binding=" << binding
            << ", layout=" << field.layout
            << ", descriptorCount=" << descriptorCount << "\n";
    }
    str << "};\n";
}

Bindings::HeapBindings Bindings::getHeapBindings (LayoutManager& lm) const
{
    using OffsetInfo = Bindings::HeapBindings::OffsetInfo;
    HeapBindings bindings(*this);;
    for (uint32_t i = 0; i < fieldCount; ++i) {
        const uint32_t binding = this->*fields[i].field;
        bindings.data[i] = { binding, fields[i].layout, 0u,
                            binding == INVALID_UINT32 ? 0 : lm.getBindingArrayElementCount(binding) };
    }

    std::sort(bindings.data.begin(), bindings.data.end(),
              [](add_cref<OffsetInfo> a, add_cref<OffsetInfo> b) noexcept {
                  return a.binding < b.binding;
              });

    uint32_t currentOffset = 0u;
    for (add_ref<OffsetInfo> info : bindings.data) {
        info.offset = currentOffset;
        currentOffset += info.descriptorCount;
    }
    /*
    std::exclusive_scan(
        bindings.data.begin(),
        bindings.data.end(),
        bindings.data.begin(),
        0u,
        OffsetInfo{ 0u, 0u, 0u },
        [](const OffsetInfo& accum, const OffsetInfo& current) noexcept -> OffsetInfo {
            return OffsetInfo{
                current.binding,
                accum.offset + accum.descriptorCount,
                current.descriptorCount
            };
        });
        */

    return bindings;
}

void Bindings::HeapBindings::print(add_cptr<char> header, add_ref<std::ostream> str) const
{
    str << (header ? header : "");
    str << "struct Bindings::HeapBindings:data {\n";
    for (uint32_t i = 0; i < fieldCount; ++i) {
        str << "  [" << i << "] " << data[i] << '\n';
    }
    str << "};\n";
}

Bindings::HeapBindings::Offsets::Offsets(
    add_cref<std::vector<LayoutManager::HeapOffset>> offsets, add_cref<Bindings> bindings)
{
    const auto offsetCount = offsets.size();
    std::vector<uint32_t> offsetsBase(offsetCount);
    std::iota(offsetsBase.begin(), offsetsBase.end(), 0);
    std::sort(offsetsBase.begin(), offsetsBase.end(),
              [&](uint32_t a, uint32_t b) {
                  return offsets[a].binding < offsets[b].binding;
              });

    std::array<uint32_t, fieldCount> fieldsBase;
    std::iota(fieldsBase.begin(), fieldsBase.end(), 0);
    std::sort(fieldsBase.begin(), fieldsBase.end(),
              [&](uint32_t a, uint32_t b) {
                  return bindings.*fields[a].field < bindings.*fields[b].field;
              });

    uint32_t checkFieldCount = 0;
    for (uint32_t i = 0; i < offsetCount && i < fieldCount; ++i)
    {
        if (bindings.*fields[fieldsBase[i]].field == offsets[offsetsBase[i]].binding)
            checkFieldCount = checkFieldCount + 1u;
    }
    ASSERTMSG(checkFieldCount == offsetCount, checkFieldCount, " == ", offsetCount);

    std::fill(std::begin(data), std::end(data), INVALID_UINT32);

    for (uint32_t i = 0; i < offsetCount; ++i) {
        /*
        std::cout << "i:" << i
            << ", offsetsBase[i]: " << offsetsBase[i]
            << ", offsets[offsetsBase[i]]: " << offsets[offsetsBase[i]] << std::endl;
        */
        this->data[bindings.fields[fieldsBase[i]].layout] = offsets[offsetsBase[i]].offset;
    }
}

void Bindings::HeapBindings::Offsets::print(add_cptr<char> header, add_ref<std::ostream> str) const
{
    str << (header ? header : "");
    str << "struct Bindings::HeapBindings::Offsets (sizeof=" << sizeof(*this) << ") {\n";
    for (uint32_t i = 0; i < fieldCount; ++i) {
        str << "  data[" << i << "] = " << data[i] << ";\n";
    }
    str << "}\n";
}

Bindings buildDescriptors(
    add_cref<Params> params,
    add_ref<RTLayoutManager> lm,
    ZTopAccelerationStructure tlas,
    uint32_t lanes,
    VkShaderStageFlags stages,
    bool heap)
{
    UNREF(params);
    ZDevice device = lm.device;

    auto stageFlags = ZShaderStageRayTracingFlags::fromFlags(stages);
    const ZBufferUsageFlags heapUsage(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    const ZBufferUsageFlags buffUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    const ZBufferUsageFlags usage = heap ? heapUsage : buffUsage;

    ZBuffer tlas1_dataIn = createBuffer<uint32_t>(device, lanes, usage);
    ZBuffer tlas1_dataOut = createBuffer<uint32_t>(device, lanes, usage);

    Bindings b;

    b.tlas1             = lm.addBinding(tlas, stageFlags);
    b.tlas1_dataIn      = lm.addBinding(tlas1_dataIn, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stages);
    b.tlas1_dataOut     = lm.addBinding(tlas1_dataOut, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stages);

    return b;
}

void populateDescriptors (add_ref<LayoutManager> lm, add_cref<Bindings> b, uint32_t lanes,
                          ZTopAccelerationStructure tlas = {})
{
    UNREF(tlas);
    std::vector<uint32_t> tlas1_dataIn(lanes);
    iotav(tlas1_dataIn, b.tlas1_data_seed, b.tlas1_data_seed_step);
    lm.writeBinding(b.tlas1_dataIn, tlas1_dataIn);
}

int compareDescriptors (add_ref<LayoutManager> lm, add_cref<Bindings> b, uint32_t lanes, add_cref<Params> params)
{
    UNREF(params);

    size_t mismatchPos = INVALID_UINT32;

    std::vector<uint32_t> tlas1_reference_data(lanes);
    iotav(tlas1_reference_data, b.tlas1_data_seed, b.tlas1_data_seed_step);

    std::vector<uint32_t> tlas1_dataOut;
    lm.readBinding(b.tlas1_dataOut, tlas1_dataOut);

    return compareData(tlas1_dataOut, tlas1_reference_data, mismatchPos) ? 0 : 1;
}

void printSummary (add_cref<Params> params, add_ref<LayoutManager> lm,
                   add_cref<Bindings> bindings, uint32_t length, uint32_t lanes)
{
    UNREF(params);
    UNREF(length);
    UNREF(lanes);
    std::vector<uint32_t> tlas1_dataOut;
    lm.readBinding(bindings.tlas1_dataOut, tlas1_dataOut);
    printData("===== Tlas1DataOut =====\n", tlas1_dataOut);
}

TriLogicInt runSetTest (add_ref<VulkanContext> ctx, add_cref<Params> params)
{
    const uint32_t lanes = 10;
    const VkShaderStageFlags stages = ZShaderStageRayTracingFlagsAll();

    SBTShaderGroup  shaderGroup0(12);
    SBTShaderGroup  shaderHitGroup0(123);
    std::vector<ZShaderModule> rtShaders;

    rtShaders = genRayTracingShaders(ctx.device, params, shaderGroup0, shaderHitGroup0);

    std::cout << __func__ << "(mode = descriptor set)\n";

    ZBtmAccelerationStructure btm;
    ZTopAccelerationStructure top;
    /*
    // Single quad spanning all ray origins; every ray hits it, so the closest-hit runs for all launch ids
    // with a divergent gl_LaunchIDEXT.x used as the (non-uniform, undecorated) descriptor index.
    const float zDepth = 5.0f;
    const float quadW = static_cast<float>(descriptorCount);
    const std::vector<tcu::Vec3> vertices{
        tcu::Vec3(0.0f, 0.0f, zDepth), tcu::Vec3(0.0f, 1.0f, zDepth),  tcu::Vec3(quadW, 0.0f, zDepth),
        tcu::Vec3(0.0f, 1.0f, zDepth), tcu::Vec3(quadW, 1.0f, zDepth), tcu::Vec3(quadW, 0.0f, zDepth),
    };
    */
    const float zDepth = 5.0f;
    const float quadW = static_cast<float>(lanes);
    const std::vector<Vec3> vertices{
        Vec3(0.0f, 0.0f, zDepth), Vec3(0.0f, 1.0f, zDepth),  Vec3(quadW, 0.0f, zDepth),
        Vec3(0.0f, 1.0f, zDepth), Vec3(quadW, 1.0f, zDepth), Vec3(quadW, 0.0f, zDepth),
    };
    ZAccelerationStructureGeometry geom1 = makeTrianglesGeometry(ctx.device, vertices, {});
    btm = createBtmAccelerationStructure({ &geom1 });
    top = createTopAccelerationStructure(ctx.device, 10);

    ZCommandPool            cmdPool         = createCommandPool(ctx.device, ctx.computeQueue);
    RTLayoutManager         lm              (ctx.device, cmdPool);
    const Bindings          bindings        = buildDescriptors(params, lm, top, lanes, stages, false);
    ZDescriptorSetLayout	dsLayout        = lm.createDescriptorSetLayout();
    ZPipelineLayout			pipelineLayout  = lm.createPipelineLayout({ dsLayout }, ZPushRange<Bindings>(stages));
    ZSpecEntry<uint32_t>    LANES           (lanes);
    ZPipeline               pipeline        = createRayTracingPipeline(rtShaders, pipelineLayout, LANES);

    populateDescriptors(lm, bindings, lanes);

    SBTHandles handles0(pipeline, shaderGroup0);
    SBT<> sbt0(handles0);

    {
        OneShotCommandBuffer cmd(cmdPool);

        commandBufferPushConstants(cmd, pipelineLayout, bindings);
        commandBufferBindPipeline(cmd, pipeline);
        commandBufferBuildAccelerationStructure(cmd, top, BLAS(btm), {/*otherInstances*/}, true);
        commandBufferTraceRays(cmd, sbt0, 10, 1);
    }

    int result = compareDescriptors(lm, bindings, lanes, params);

    printSummary(params, lm, bindings, 0, lanes);
    std::cout << "Done...\n";
    return result;
}

void replaceAsHandle (ZBuffer buffer, ZTopAccelerationStructure tlas, add_cref<Params> params)
{
    const VkAccelerationStructureKHR handle = *tlas;
    const VkDeviceAddress addr = accelerationStructureGetDeviceAddress(tlas);
    const VkDeviceAddress heapAddr = bufferGetAddress(buffer);
    std::cout
        << std::hex
        << "heap:" << heapAddr
        << ", handle:" << handle << '(' << (uint64_t)handle << ')'
        << ", address:" << addr << std::dec << std::endl;
    std::cout << "heap dividable by "
              << "4:" << boolean(heapAddr % 4 == 0)
              << ", 8:" << boolean(heapAddr % 8 == 0)
              << ", 16:" << boolean(heapAddr % 16 == 0)
              << ", 32:" << boolean(heapAddr % 32 == 0) << std::endl;

    LayoutManager lm(buffer.getParam<ZDevice>());
    lm.addBinding(buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    LayoutManager::BindingRW rw;
    rw.requestedElementCount = 1;
    std::vector<VkAccelerationStructureKHR> strs;
    lm.readBinding(0, strs, rw);
    std::cout << "Before replacing handle: " << strs.size() << ", 0:" << strs[0] << std::endl;
    if (params.replaceAsHandle && params.bindless)
    {
        std::cout << "Replacing a handle\n";
        strs[0] = handle;
        lm.writeBinding(0, strs, rw);
    }
    lm.readBinding(0, strs, rw);
    std::cout << "After replacing handle: " << strs.size() << ", 0:" << strs[0] << std::endl;
}

void swapAddress (ZBuffer buffer, add_cref<Params> params)
{
    LayoutManager lm(buffer.getParam<ZDevice>());
    lm.addBinding(buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    LayoutManager::BindingRW rw;
    rw.requestedElementCount = 2;
    std::vector<VkDeviceAddress> addr;
    lm.readBinding(0, addr, rw);
    std::cout << "Before swap: " << addr.size() << ", 0:" << std::hex << addr[0] << ", 1:" << addr[1] << std::dec << std::endl;
    if (params.swapAddress && params.bindless)
    {
        std::cout << "Swaping address\n";
        const VkDeviceAddress temp = addr[0];
        addr[0] = addr[1];
        addr[1] = temp;
        lm.writeBinding(0, addr, rw);
    }
    lm.readBinding(0, addr, rw);
    std::cout << "After swap: " << addr.size() << ", 0:" << std::hex << addr[0] << ", 1:" << addr[1] << std::dec << std::endl;
}

TriLogicInt runHeapTest (add_ref<VulkanContext> ctx, add_cref<Params> params)
{
    add_cref<GlobalAppFlags> gf = getGlobalAppFlags();

    const uint32_t lanes = 10;
    const VkShaderStageFlags stages = ZShaderStageRayTracingFlagsAll();

    SBTShaderGroup  shaderGroup0(12);
    SBTShaderGroup  shaderHitGroup0(123);
    std::vector<ZShaderModule> rtShaders;

    rtShaders = genRayTracingShaders(ctx.device, params, shaderGroup0, shaderHitGroup0);

    std::cout << __func__ << "(mode = " << (params.bindless ? "bindless" : "mapping") << ")\n";

    ZBtmAccelerationStructure btm;
    ZTopAccelerationStructure top;
    const float zDepth = 5.0f;
    const float quadW = static_cast<float>(lanes);
    const std::vector<Vec3> vertices{
        Vec3(0.0f, 0.0f, zDepth), Vec3(0.0f, 1.0f, zDepth),  Vec3(quadW, 0.0f, zDepth),
        Vec3(0.0f, 1.0f, zDepth), Vec3(quadW, 1.0f, zDepth), Vec3(quadW, 0.0f, zDepth),
    };
    ZAccelerationStructureGeometry geom1 = makeTrianglesGeometry(ctx.device, vertices, {});
    btm = createBtmAccelerationStructure({ &geom1 });
    top = createTopAccelerationStructure(ctx.device, 10);

    ZCommandPool            cmdPool         = createCommandPool(ctx.device, ctx.computeQueue);
    RTLayoutManager         lm              (ctx.device, cmdPool);
    const Bindings          bindings        = buildDescriptors(params, lm, top, lanes, stages, true);
    ZBuffer                 heap            = lm.createDescriptorHeap();
    VkPipelineCreateFlags2  vCreateFlags     = params.bindless
                                                ? VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT
                                                : 0;
    ZDistType<Flags2, VkPipelineCreateFlags2> zCreateFlags(vCreateFlags);

    auto allDescriptorTypes = makeDescriptorTypeVector();
    if (params.bindless && false == params.dontExcludeAses)
        allDescriptorTypes.erase(std::remove(allDescriptorTypes.begin(), allDescriptorTypes.end(),
                                             VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR), allDescriptorTypes.end());
    ASSERTMSG(allDescriptorTypes.size(), "allDescriptorTypes size must not be 0");
    auto firstNotAS = *std::find_if(allDescriptorTypes.begin(), allDescriptorTypes.end(),
                                    [](VkDescriptorType type) {
                                        return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR != type; });

    ZDescriptorHeapMappings mappings        = params.bindless
                                                ? lm.getDescriptorHeapMappings(firstNotAS, allDescriptorTypes, false)
                                                : lm.getDescriptorHeapMappings();
    const auto mappingCount = mappings.getMappingCount(); UNREF(mappingCount);
    ZSpecEntry<uint32_t>    LANES           (lanes);
    ZPipeline               pipeline        = createRayTracingPipeline(rtShaders, zCreateFlags, mappings, LANES);

    SBTHandles handles0(pipeline, shaderGroup0);
    SBT<> sbt0(handles0);

    swapAddress(heap, params);
    replaceAsHandle(heap, top, params);
    populateDescriptors(lm, bindings, lanes);

    auto                    heapOffsets     = lm.getDescriptorHeapOffsets();
    Bindings::HeapBindings  heapBindings    = bindings.getHeapBindings(lm);
    auto                    offsets         = heapBindings.getOffsets(heapOffsets);

    if (gf.verbose && params.bindless == false)
    {
        auto writer = [](add_ref<std::ostream> str,
                   add_cref<VkDescriptorSetAndBindingMappingEXT> b,
                   size_t index, uint32_t indent)
        {

        };

        mappings.print(std::cout, writer);
    }

    bindings.print("ORIGINAL: ", std::cout, lm, false);
    offsets.print("Static offsets: ", std::cout);

    {
        OneShotCommandBuffer cmd(cmdPool);
        commandBufferBindPipeline(cmd, pipeline);
        commandBufferPushData(cmd, 0, offsets.data, decltype(offsets)::Size);
        commandBufferBindResourceHeap(cmd, heap);
        commandBufferBuildAccelerationStructure(cmd, top, BLAS(btm), {/*otherInstances*/}, true);
        commandBufferTraceRays(cmd, sbt0, 10, 1);
    }

    int result = compareDescriptors(lm, bindings, lanes, params);

    printSummary(params, lm, bindings, 0, lanes);
    std::cout << "Done...\n";
    return result;
}

} // unnamed namespace

template<> struct TestRecorder<ACCELERATION_STRUCT_HEAP>
{
    static bool record(TestRecord&);
};
bool TestRecorder<ACCELERATION_STRUCT_HEAP>::record (TestRecord& record)
{
    record.name = "as_heap";
    record.call = &prepareTest;
    return true;
}
