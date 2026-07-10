#include "nothingComputeTests.hpp"
#include "vtfBacktrace.hpp"
#include "vtfContext.hpp"
#include "vtfProgramCollection.hpp"
//#include "vtfDSBMgr.hpp"
#include "vtfRTLayoutManager.hpp"
#include "vtfZPipeline.hpp"
#include "vtfZCommandBuffer.hpp"
#include "vtfZUtils.hpp"
#include "vtfVertexInput.hpp"
#include <numeric>
#include "demangle.hpp"
#include "vtfCommandLine.hpp"

#ifdef VTF_LIBS_VERSION_ENABLED
#include "vtf_libs_version.hpp"
#endif

namespace
{
using namespace vtf;

struct Params
{
    add_cref<std::string> assets;
    Params(add_cref<std::string> assets_) : assets(assets_) {}
    uint32_t summaryLength = 0;
    uint32_t lanes = 2;
    bool set = false;
    bool heap = false;
    bool bindless = false;
    bool raytracing = false;
    bool read_as_sizeof = false;
    static OptionParser<Params> getParser(add_ref<Params>);
};
constexpr Option optionSet{ "--set", 0 };
constexpr Option optionHeap{ "--heap", 0 };
constexpr Option optionBindless{ "--bindless", 0 };
constexpr Option optionRaytracing{ "--raytracing", 0 };
constexpr Option optionReadAsSizeof{ "--read-as-sizeof", 0 };
constexpr Option optionLanes{ "-lanes", 1 };
constexpr Option optionSummaryLength{ "-summary-length", 1 };
OptionParser<Params> Params::getParser(add_ref<Params> p)
{
    OptionParser<Params> op(p);

    op.addOption(&Params::set, optionSet, "descriptor set only", { p.set });
    op.addOption(&Params::heap, optionHeap, "descriptor heap fixed bound mode", { p.heap });
    op.addOption(&Params::bindless, optionBindless, "descriptor heap bindless mode", { p.bindless });
    op.addOption(&Params::raytracing, optionRaytracing, "enable ray tracing pipeline", { p.raytracing });
    op.addOption(&Params::lanes, optionLanes, "a cout of lanes to run", { p.lanes });
    op.addOption(&Params::summaryLength, optionSummaryLength, "summary buffer print length", { p.summaryLength });
    op.addOption(&Params::read_as_sizeof, optionReadAsSizeof, "read acceleration structure sizeof", { p.read_as_sizeof });

    return op;
}

TriLogicInt runDescriptorSetTest (add_ref<VulkanContext> ctx, add_cref<Params> params);
TriLogicInt runDescriptorHeapTest (add_ref<VulkanContext> ctx, add_cref<Params> params);

TriLogicInt prepareTest(const TestRecord& record, add_ref<CommandLine> cmdLine)
{
    UNREF(cmdLine);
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
    if (params.lanes < 2) params.lanes = 2;
    if (params.bindless) {
        params.heap = true;
    }
    if (params.read_as_sizeof) {
        params.set = false;
        params.heap = true;
        params.bindless = false;
        params.raytracing = true;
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

        if (params.raytracing)
        {
            onEnablingRayTracingFeatures(caps);
        }
    };

    auto printPhysicalDevice = [](ZDevice device)
    {
        const auto p = deviceGetPhysicalProperties(device);
        ::vtf::printPhysicalDevice(p, std::cout);
    };

    TriLogicInt setResult, heapResult;
    if (params.set) {
        VulkanContext ctx(record.name, gf.layers, {}, {}, onEnablingFeatures, Version(1, 2), gf.debugPrintfEnabled);
        printPhysicalDevice(ctx.device);
        setResult = runDescriptorSetTest(ctx, params);
    }
    if (params.heap) {
        VulkanContext ctx(record.name, gf.layers, {}, {}, onEnablingFeatures, Version(1, 2), gf.debugPrintfEnabled);
        printPhysicalDevice(ctx.device);
        heapResult = runDescriptorHeapTest(ctx, params);
    }
    return TriLogicInt(setResult, {heapResult});
}

ZShaderModule genShader (ZDevice device, add_cref<std::string> fileName, add_cref<Params> params)
{
    //add_cref<GlobalAppFlags> gf = getGlobalAppFlags();
    ProgramCollection programs(device, params.assets);
    programs.addFromFile(VK_SHADER_STAGE_COMPUTE_BIT, fileName);
    programs.buildAndVerify(Version(1, 4), Version(1, 4), true, true, true);
    return programs.getShader(VK_SHADER_STAGE_COMPUTE_BIT);
}

using SBTShaderGroup = RTShaderCollection::SBTShaderGroup;
std::vector<ZShaderModule> genRayTracingShaders(
    ZDevice device, add_cref<Params> params, SBTShaderGroup group, SBTShaderGroup hitGroup)
{
    RTShaderCollection coll(device, params.assets);

    const std::string rgen  = params.bindless
                                ? "texel_heap.rgen"
                                : params.read_as_sizeof
                                    ? "read_as_sizeof.rgen.spvasm"
                                    : "texel_set.rgen";
    const std::string rchit = params.bindless ? "texel_heap.rchit" : "texel_set.rchit";
    const std::string rmiss = params.bindless ? "texel_heap.rmiss" : "texel_set.rmiss";

    coll.addFromFile(group, VK_SHADER_STAGE_RAYGEN_BIT_KHR, rgen);
    coll.addFromFile(group, hitGroup, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, rchit);
    coll.addFromFile(group, VK_SHADER_STAGE_MISS_BIT_KHR, rmiss);

    coll.buildAndVerify(Version(1, 4), Version(1, 4), true, true, true);

    return coll.getAllShaders();
}

struct Bindings
{
    uint32_t tlas1;
    uint32_t sto;               // uint32[lanes]
    uint32_t tex_standalone;    // RGB[lanes]
    uint32_t img_standalone;    // RG[lanes]
    uint32_t tex_array;     // RGB[lanes][lanes]
    uint32_t img_array;     // RG[lanes[lanes]
    uint32_t buffers1;   // RGBA[lanes]
    uint32_t buffers2;
    uint32_t buffers3;
    uint32_t buffers4;
    uint32_t tlas2;
    uint32_t tlas_data;
    uint32_t tlases;
    Bindings ();
    void print (add_cptr<char> header, add_ref<std::ostream> str, add_ref<LayoutManager> lm, bool sorted = false) const;

    struct FieldDesc {
        uint32_t Bindings::* field;
        uint32_t        layout;
        add_cptr<char> name;
    };
    static constexpr FieldDesc fields[]{
          { &Bindings::tlas1,          0, "tlas1" }
        , { &Bindings::sto,            1, "sto" }
        , { &Bindings::tex_standalone, 2, "txt_standalone" }
        , { &Bindings::img_standalone, 3, "img_standalone" }
        , { &Bindings::tex_array,      4, "tex_array" }
        , { &Bindings::img_array,      5, "img_array" }
        , { &Bindings::buffers1,       6, "buffers1" }
        , { &Bindings::buffers2,       7, "buffers2" }
        , { &Bindings::buffers3,       8, "buffers3" }
        , { &Bindings::buffers4,       9, "buffers4" }
        , { &Bindings::tlas2,         10, "tlas2" }
        , { &Bindings::tlas_data,     11, "tlas_data" }
        , { &Bindings::tlases,        12, "tlases" }
    };
    static constexpr std::size_t fieldCount = std::size(fields);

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
        void assignOffsets(add_cref<std::vector<uint32_t>> offsets);

        struct Offsets
        {
            Offsets(add_cref<std::vector<LayoutManager::HeapOffset>>, add_cref<Bindings>);
            uint32_t data[fieldCount];
            void print(add_cptr<char> header, add_ref<std::ostream> str) const;
        };
        Offsets getOffsets(add_cref<std::vector<LayoutManager::HeapOffset>> offsets) const {
            return Offsets(offsets, bindings);
        }
    };
    HeapBindings getHeapBindings(LayoutManager& lm) const;
};
Bindings::Bindings ()
    : tlas1         (INVALID_UINT32)
    , sto           (INVALID_UINT32)
    , tex_standalone(INVALID_UINT32)
    , img_standalone(INVALID_UINT32)
    , tex_array     (INVALID_UINT32)
    , img_array     (INVALID_UINT32)
    , buffers1      (INVALID_UINT32)
    , buffers2      (INVALID_UINT32)
    , buffers3      (INVALID_UINT32)
    , buffers4      (INVALID_UINT32)
    , tlas2         (INVALID_UINT32)
    , tlas_data     (INVALID_UINT32)
    , tlases        (INVALID_UINT32)
{
}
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

void Bindings::HeapBindings::assignOffsets(add_cref<std::vector<uint32_t>> offsets)
{
    ASSERTMSG(offsets.size() == fieldCount, "???");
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
    VkShaderStageFlags stageShaderFlags,
    bool heap)
{
    stageShaderFlags |= ZShaderStageRayTracingFlagsAll();
    auto rtShaderFlags = ZShaderStageRayTracingFlags::fromFlags(stageShaderFlags);

    ZDevice device = lm.device;

    const ZBufferUsageFlags heapUsage(VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT,
                                    VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    const ZBufferUsageFlags buffUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    const ZBufferUsageFlags usage = heap ? heapUsage : buffUsage;

    ZBuffer sto = createBuffer<uint32_t>(device, 256, usage);
    ZBuffer tlas_data = createBuffer<uint32_t>(device, lanes + Bindings::fieldCount, usage);
    ZBuffer tlases = createBuffer<VkDeviceAddress /*VkAccelerationStructureKHR*/>(device, 3, usage);
    ZTexelBuffer<VK_FORMAT_R32G32B32_UINT> tex_standalone(device, false, lanes, usage);
    ZTexelBuffer<VK_FORMAT_R32G32_UINT> img_standalone(device, true, lanes, usage);

    std::vector<ZTexelBuffer<VK_FORMAT_R32G32B32_UINT>> tex_array;
    tex_array.reserve(lanes);

    std::vector<ZTexelBuffer<VK_FORMAT_R32G32_UINT>> img_array;
    img_array.reserve(lanes);

    std::vector<ZBuffer> buffers1; buffers1.reserve(lanes);
    std::vector<ZBuffer> buffers2; buffers2.reserve(lanes);
    std::vector<ZBuffer> buffers3; buffers3.reserve(lanes);
    std::vector<ZBuffer> buffers4; buffers4.reserve(lanes);
    
    for (uint32_t i = 0; i < lanes; ++i)
    {
        tex_array.emplace_back(false, lanes, usage);
        img_array.emplace_back(true, lanes, usage);
        buffers1.push_back(createBuffer<UVec4>(device, lanes, usage));
        buffers2.push_back(createBuffer<UVec4>(device, lanes, usage));
        buffers3.push_back(createBuffer<UVec4>(device, lanes, usage));
        buffers4.push_back(createBuffer<UVec4>(device, lanes, usage));
    }

    Bindings b;

    b.tlas1             = params.raytracing ? lm.addBinding(tlas, rtShaderFlags) : INVALID_UINT32;
    b.sto               = lm.addBinding(sto, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    b.buffers1          = lm.addArrayBinding(buffers1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stageShaderFlags);
    b.img_standalone    = lm.addBinding(img_standalone);
    b.buffers2          = lm.addArrayBinding(buffers2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stageShaderFlags);
    b.tex_array         = lm.addArrayBinding(tex_array, stageShaderFlags);
    b.buffers3          = lm.addArrayBinding(buffers3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stageShaderFlags);
    b.img_array         = lm.addArrayBinding(img_array, stageShaderFlags);
    b.tex_standalone    = lm.addBinding(tex_standalone);
    b.buffers4          = lm.addArrayBinding(buffers4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stageShaderFlags);

    ASSERTION(params.raytracing == false || tlas.has_handle());
    b.tlas2             = params.raytracing ? lm.addBinding(tlas, rtShaderFlags) : INVALID_UINT32;
    b.tlas_data         = lm.addBinding(tlas_data, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stageShaderFlags);
    b.tlases            = lm.addBinding(tlases, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, stageShaderFlags);

    return b;
}

template<class V, size_t N> void iotav(std::vector<VecX<V,N>>& vv, uint32_t seed, uint32_t step = 1)
{
    for (add_ref<VecX<V,N>> v : vv)
        for (add_ref<V> u : v)
        {
            u = seed;
            seed += step;
        }
}

template<class V, size_t N> void iotav(std::vector<VecX<V, N>>& vv, VecX<V, N> seed,
    uint32_t step = 1, uint32_t incrementElement = 0)
{
    for (add_ref<VecX<V,N>> u : vv)
    {
        u = seed;
        seed[incrementElement] += step;
    }
}

template<class Y> void iotav(std::vector<Y>& v, uint32_t seed, uint32_t step = 1)
{
    for (add_ref<Y> y : v)
    {
        y = seed;
        seed += step;
    }
}

void populateDescriptors(add_ref<LayoutManager> lm, add_cref<Bindings> b, uint32_t lanes,
    ZTopAccelerationStructure tlas = {})
{
    if (b.tlases != INVALID_UINT32 && tlas.has_handle())
    {
        std::vector<VkDeviceAddress /*VkAccelerationStructureKHR*/> tlases(lm.getBindingArrayElementCount(b.tlases));
        std::fill(tlases.begin(), tlases.end(), accelerationStructureGetDeviceAddress(tlas));
        lm.writeBinding(b.tlases, tlases);
    }

    if (b.sto != INVALID_UINT32) {
        std::vector<uint32_t> stoData(lanes);
        iotav(stoData, 17, 0);
        lm.writeBinding(b.sto, stoData);
    }

    {
        std::vector<UVec4> bufferData(lanes);
        uint32_t buffers[]{ b.buffers1, b.buffers2, b.buffers3, b.buffers4 };
        for (uint32_t ib = 0; ib < std::size(buffers); ++ib)
        {
            uint32_t bb = buffers[ib];

            for (uint32_t lane = 0; lane < lanes; ++lane)
            {
                LayoutManager::BindingRW rw;
                rw.descriptorArrayElement = lane;

                auto k = (lanes * 4) * (ib * lanes + lane);

                iotav(bufferData, k);
                lm.writeBinding(bb, bufferData, rw);
            }
        }
        std::cout << '\n';
    }

    {
        std::vector<UVec2> imgData(lanes);
        if (b.img_standalone != INVALID_UINT32) {
            iotav(imgData, 131, 0);
            lm.writeBinding(b.img_standalone, imgData);
        }

        if (b.img_array != INVALID_UINT32) {
            for (uint32_t i = 0; i < lanes; ++i) {
                iotav(imgData, 137 + i, 0);
                LayoutManager::BindingRW rw;
                rw.descriptorArrayElement = i;
                lm.writeBinding(b.img_array, imgData, rw);
            }
        }
    }

    {
        std::vector<UVec3> texData(lanes);
        if (b.tex_standalone != INVALID_UINT32) {
            iotav(texData, 928);
            lm.writeBinding(b.tex_standalone, texData);
        }

        if (b.tex_array != INVALID_UINT32) {
            for (uint32_t i = 0; i < lanes; ++i) {
                iotav(texData, (i + 1) * 100, 4);
                LayoutManager::BindingRW rw;
                rw.descriptorArrayElement = i;
                lm.writeBinding(b.tex_array, texData, rw);
            }
        }
    }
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

template<class CntA, class CntB> size_t compareData(const CntA& a, const CntB& b)
{
    if (a.size() != b.size())
        return std::min(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i)
        if (a[i] != b[i])
            return i;
    return std::min(a.size(), b.size());
}

template<class CntA, class CntB, class CmpAAA> size_t
compareData(const std::vector<CntA>& a, const std::vector<CntB>& b, CmpAAA&& cmp)
{
    if (a.size() != b.size())
        return std::min(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i)
    {
        if (false == cmp(a[i], b[i]))
            return i;
    }
    return std::min(a.size(), b.size());
}

int compareDescriptors(add_ref<LayoutManager> lm, add_cref<Bindings> b, add_cref<Params> params)
{
    if (params.raytracing)
    {
        std::vector<uint32_t> tlas_data;
        lm.readBinding(b.tlas_data, tlas_data);
        printData("Ray Tracing Result:\n", tlas_data);
    }

    if (b.img_standalone != INVALID_UINT32 || b.img_array != INVALID_UINT32)
    {
        std::vector<UVec2> inImgData(params.lanes), outImgData;

        if (b.img_standalone != INVALID_UINT32) {
            iotav(inImgData, 131, 0);
            lm.readBinding(b.img_standalone, outImgData);

            if (auto diff_img_data = compareData(inImgData, outImgData); diff_img_data < inImgData.size())
            {
                std::cout << "cons data img_standalone, binding=" << b.img_standalone
                    << " mismatch at " << diff_img_data << std::endl;
                return 1;
            }
        }

        for (uint32_t i = 0; i < params.lanes && b.img_array != INVALID_UINT32; ++i) {
            LayoutManager::BindingRW rw;
            rw.descriptorArrayElement = i;

            iotav(inImgData, 137 + i, 0);
            lm.readBinding(b.img_array, outImgData, rw);

            if (auto diff_img_data = compareData(inImgData, outImgData); diff_img_data < inImgData.size())
            {
                std::cout << "cons data img_standalone, binding=" << b.img_array
                    << " mismatch at " << diff_img_data << " in array " << i
                    << ", expected " << inImgData[diff_img_data] << " got " << outImgData[diff_img_data]
                    << std::endl;
                return 1;
            }
        }
    }

    std::vector<UVec3> texStandaloneData, texStandaloneReferenceData(params.lanes);
    iotav(texStandaloneReferenceData, 928);
    lm.readBinding(b.tex_standalone, texStandaloneData);
    if (auto diff = compareData(texStandaloneData, texStandaloneReferenceData); diff < params.lanes) {
        std::cerr << "TexStandalone, binding=" << b.tex_standalone << ", mismatch at " << diff
            << ", expected " << texStandaloneReferenceData[diff]
            << " got " << texStandaloneData[diff] << std::endl;
        return 1;
    }

    std::vector<UVec4> bufferData, bufferReferenceData(params.lanes);
    for (uint32_t lane = 0; lane < params.lanes && b.buffers1 != INVALID_UINT32; ++lane)
    {
        LayoutManager::BindingRW rw;
        rw.descriptorArrayElement = lane;
        lm.readBinding(b.buffers1, bufferData, rw);

        for (uint32_t k = 0; k < params.lanes; ++k)
        {
            constexpr uint32_t incrementStep = 1;
            constexpr uint32_t incrementComponent = 1;
            iotav(bufferReferenceData,
                UVec4(lane+1, 1, 
                    texStandaloneData[lane].z(),
                    texStandaloneData[lane].x()
                ),
                incrementStep, incrementComponent);

            if (auto diff = compareData(bufferReferenceData, bufferData); diff < params.lanes)
            {
                std::cerr << "Buffer1, binding=" << b.buffers1
                    << " mismatch at " << diff << " in array " << k
                    << ", expected " << bufferReferenceData[diff] << " got " << bufferData[diff]
                    << std::endl;
                return 1;
            }

        }
    }

    uint32_t buffers[]{ b.buffers1, b.buffers2, b.buffers3, b.buffers4 };
    for (uint32_t ib = 0; ib < std::size(buffers); ++ib)
    {
        uint32_t bb = buffers[ib];

        for (uint32_t lane = 0; lane < params.lanes; ++lane)
        {
            LayoutManager::BindingRW rw;
            rw.descriptorArrayElement = lane;
            lm.readBinding(bb, bufferData, rw);
            printData(("Buffers"
                + std::to_string(ib + 1) +
                "[" + std::to_string(rw.descriptorArrayElement) + "]").c_str(), bufferData);
        }
    }

    return 0;
}

void printSummary(
    add_cref<Params> params,
    add_ref<LayoutManager> lm, add_cref<Bindings> b, uint32_t elementsToPrint, uint32_t lanes)
{
    std::vector<uint32_t> summary;
    lm.readBinding(b.sto, summary);
    elementsToPrint = elementsToPrint == 0 ? lanes : elementsToPrint % summary.size();
    printData("SummaryBuffer:", summary, elementsToPrint);

    if (params.read_as_sizeof)
    {
        ASSERTMSG(summary.size() >= 2, summary.size(), " >= 2");
        std::cout << "Executed lanes: " << summary[0] << std::endl
            << "OpConstantSizeOfEXT %uint OpTypeAccelerationStructureKHR = " << summary[1] << std::endl;
    }
}

TriLogicInt runDescriptorSetTest (add_ref<VulkanContext> ctx, add_cref<Params> params)
{
    const uint32_t lanes = params.lanes;

    const VkShaderStageFlags stage = [&]
    {
        VkShaderStageFlags flags = VK_SHADER_STAGE_COMPUTE_BIT;
        if (params.raytracing)
            flags |= ZShaderStageRayTracingFlagsAll();
        return flags;
    }();

    ZShaderModule			shader;

    SBTShaderGroup  shaderGroup0(12);
    SBTShaderGroup  shaderHitGroup0(123);
    std::vector<ZShaderModule> rtShaders;

    if (params.raytracing)
    {
        rtShaders = genRayTracingShaders(ctx.device, params, shaderGroup0, shaderHitGroup0);
    }
    else
    {
        shader = genShader(ctx.device, "texel_set.comp", params);
    }

#ifdef VTF_LIBS_VERSION_ENABLED
    std::cout << "VtfLibsCurrentVersion: " << VtfLibsCurrentVersion << std::endl;
#else
    std::cout << "VtfLibsCurrentVersion unavailable\n";
#endif
    std::cout << __func__ << "(mode = descriptor set)\n";

    ZBtmAccelerationStructure btm;
    ZTopAccelerationStructure top;
    if (params.raytracing)
    {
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
    }

    ZCommandPool            cmdPool         = createCommandPool(ctx.device, ctx.computeQueue);
    RTLayoutManager         lm              (ctx.device, cmdPool);
    const Bindings          bindings        = buildDescriptors(params, lm, top, lanes, stage, false);
    ZDescriptorSetLayout	dsLayout        = lm.createDescriptorSetLayout();
    ZPipelineLayout			pipelineLayout  = lm.createPipelineLayout({ dsLayout }, ZPushRange<Bindings>(stage));
    ZSpecEntry<uint32_t>    LANES           (lanes);
    ZPipeline               pipeline = params.raytracing
                                            ? createRayTracingPipeline(rtShaders, pipelineLayout, LANES)
                                            : createComputePipeline(shader, pipelineLayout, LANES);

    populateDescriptors(lm, bindings, lanes);

    std::optional<SBTHandles> handles0;
    std::optional<SBT<>> sbt0;
    if (params.raytracing)
    {
        handles0.emplace(pipeline, shaderGroup0);
        sbt0.emplace(*handles0);
    }

    {
        OneShotCommandBuffer cmd(cmdPool);

        commandBufferPushConstants(cmd, pipelineLayout, bindings);

        if (params.raytracing)
        {
            commandBufferBindPipeline(cmd, pipeline);
            commandBufferBuildAccelerationStructure(cmd, top, BLAS(btm), {/*otherInstances*/}, true);
            commandBufferTraceRays(cmd, *sbt0, lanes, 1);
        }
        else
        {          
            commandBufferBindPipeline(cmd, pipeline);
            commandBufferDispatch(cmd);
        }
    }

    int result = compareDescriptors(lm, bindings, params);

    printSummary(params, lm, bindings, params.summaryLength, lanes);
    std::cout << "Done...\n";
    return result;
}

TriLogicInt runDescriptorHeapTest (add_ref<VulkanContext> ctx, add_cref<Params> params)
{
    add_cref<ZDeviceInterface> di           = ctx.device.getInterface();
    std::cout << __func__ << "(mode=" << (params.bindless ? "bindless" : "fixed bound") << ")\n";

    const uint32_t          lanes           = params.lanes;
    const VkShaderStageFlags stage          = VK_SHADER_STAGE_COMPUTE_BIT;
    ZShaderModule			shader;

    SBTShaderGroup          shaderGroup0    (123);
    SBTShaderGroup          shaderHitGroup0 (98);
    std::vector<ZShaderModule> rtShaders;

    if (params.raytracing)
    {
        rtShaders = genRayTracingShaders(ctx.device, params, shaderGroup0, shaderHitGroup0);
    }
    else
    {
        shader = genShader(ctx.device, (params.bindless ? "texel_heap.comp" : "texel_set.comp"), params);
    }

    ZBtmAccelerationStructure blas;
    ZTopAccelerationStructure tlas;
    if (params.raytracing)
    {
        const float zDepth = 5.0f;
        const float quadW = static_cast<float>(lanes);
        const std::vector<Vec3> vertices{
            Vec3(0.0f, 0.0f, zDepth), Vec3(0.0f, 1.0f, zDepth),  Vec3(quadW, 0.0f, zDepth),
            Vec3(0.0f, 1.0f, zDepth), Vec3(quadW, 1.0f, zDepth), Vec3(quadW, 0.0f, zDepth),
        };
        ZAccelerationStructureGeometry geom1 = makeTrianglesGeometry(ctx.device, vertices, {});
        blas = createBtmAccelerationStructure({ &geom1 });

        tlas = createTopAccelerationStructure(ctx.device, 10);
    }

    ZCommandPool            cmdPool         = createCommandPool(ctx.device, ctx.computeQueue);
    RTLayoutManager         lm              (ctx.device, cmdPool);
    const Bindings          bindings        = buildDescriptors(params, lm, tlas, lanes, stage, true);

    ZSpecEntry<uint32_t>    LANES           (lanes);
    const ZDescriptorHeapMappings mappings  =
        lm.getDescriptorHeapMappings(0u, VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT);
    ZBuffer					heap		    = lm.createDescriptorHeap();
    const ZDistType<Flags2, VkPipelineCreateFlags2> flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;
    ZPipeline				pipeline        = 
                                    params.raytracing
                                        ? params.bindless
                                            ? createRayTracingPipeline(rtShaders, flags, LANES)
                                            : createRayTracingPipeline(rtShaders, mappings, flags, LANES)
                                        : params.bindless
                                            ? createComputePipeline(shader, flags, LANES)
                                            : createComputePipeline(shader, mappings, flags, LANES);

    populateDescriptors(lm, bindings, lanes, tlas);

    bindings.print("ORIGINAL: ", std::cout, lm, false);
    bindings.print("SORTED: ", std::cout, lm, true);
    Bindings::HeapBindings heapBindings = bindings.getHeapBindings(lm);

    std::vector<LayoutManager::HeapOffset> dyna_offsets = lm.getDescriptorHeapOffsets();
    printData("Dynamic offsets: ", dyna_offsets, INVALID_UINT32, true);
    Bindings::HeapBindings::Offsets offsets = heapBindings.getOffsets(dyna_offsets);
    offsets.print("Static offsets: ", std::cout);

    VkPushDataInfoEXT pushInfo{};
    pushInfo.sType = VK_STRUCTURE_TYPE_PUSH_DATA_INFO_EXT;
    pushInfo.data.address = offsets.data;
    pushInfo.data.size = sizeof(Bindings::HeapBindings::Offsets::data);
    static_assert(sizeof(uint32_t) * 13 == sizeof(Bindings::HeapBindings::Offsets::data), "???");

    std::optional<SBTHandles> handles0;
    std::optional<SBT<>> sbt0;
    if (params.raytracing)
    {
        handles0.emplace(pipeline, shaderGroup0);
        sbt0.emplace(*handles0);
    }

    {
        OneShotCommandBuffer cmd(cmdPool);

        VTF_CALL_CHECK(di.vkCmdPushDataEXT, **cmd, &pushInfo);
        commandBufferBindResourceHeap(cmd, heap);

        if (params.raytracing)
        {
            commandBufferBindPipeline(cmd, pipeline);
            commandBufferBuildAccelerationStructure(cmd, tlas, BLAS(blas), {/*otherInstances*/}, true);
            commandBufferTraceRays(cmd, *sbt0, lanes, 1);
        }
        else
        {
            commandBufferBindPipeline(cmd, pipeline, false);
            commandBufferDispatch(cmd);
        }
    }

    int result = compareDescriptors(lm, bindings, params);

    printSummary(params, lm, bindings, params.summaryLength, lanes);
    std::cout << "Done...\n";
    return result;
}

} // unnamed namespace

template<> struct TestRecorder<NOTHING_COMPUTE>
{
	static bool record(TestRecord&);
};
bool TestRecorder<NOTHING_COMPUTE>::record(TestRecord& record)
{
	record.name = "nothing_compute";
	record.call = &prepareTest;
	return true;
}
