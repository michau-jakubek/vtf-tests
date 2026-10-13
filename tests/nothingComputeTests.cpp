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
#include "vtfIotaUtils.hpp"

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
    bool noBuildAlways = false;
    static OptionParser<Params> getParser(add_ref<Params>);
};
constexpr Option optionSet{ "--set", 0 };
constexpr Option optionHeap{ "--heap", 0 };
constexpr Option optionBindless{ "--bindless", 0 };
constexpr Option optionRaytracing{ "--raytracing", 0 };
constexpr Option optionReadAsSizeof{ "--read-as-sizeof", 0 };
constexpr Option optionNoBuildAlways{ "--no-build-always", 0 };
constexpr Option optionLanes{ "-lanes", 1 };
constexpr Option optionSummaryLength{ "-summary-length", 1 };
OptionParser<Params> Params::getParser(add_ref<Params> p)
{
    OptionParser<Params> op(p);

    op.addOption(&Params::set, optionSet,
        "descriptor set only", { p.set });
    op.addOption(&Params::heap, optionHeap,
        "descriptor heap fixed bound mode", { p.heap });
    op.addOption(&Params::bindless, optionBindless,
        "descriptor heap bindless mode", { p.bindless });
    op.addOption(&Params::raytracing, optionRaytracing,
        "enable ray tracing pipeline", { p.raytracing });
    op.addOption(&Params::lanes, optionLanes,
        "a cout of lanes to run", { p.lanes });
    op.addOption(&Params::summaryLength, optionSummaryLength,
        "summary buffer print length", { p.summaryLength });
    op.addOption(&Params::read_as_sizeof, optionReadAsSizeof,
        "read acceleration structure sizeof", { p.read_as_sizeof });
    op.addOption(&Params::noBuildAlways, optionNoBuildAlways,
        "prevents from building the shaders each time an application is run",
        { p.noBuildAlways });

    return op;
}

TriLogicInt runDescriptorSetTest (add_ref<VulkanContext> ctx, add_cref<Params> params);
TriLogicInt runDescriptorHeapTest (add_ref<VulkanContext> ctx, add_cref<Params> params);

TriLogicInt prepareTest (const TestRecord& record, add_ref<CommandLine> cmdLine)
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
            onEnablingDescriptorHeapFeatures(caps);
        }

        if (params.raytracing)
        {
            onEnablingRayTracingFeatures(caps);
        }
    };

    auto printPhysicalDevice = [](ZDevice device)
    {
        ::vtf::printPhysicalDevice(device, std::cout);
        std::cout << std::endl;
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
    uint32_t i2d_standalone;
    uint32_t i2d_array;
    const uint32_t tex_standalone_init = 928;
    const uint32_t img_standalone_init = 137;
    const uint32_t tex_array_init = 471;
    const uint32_t img_array_init = 293;
    Bindings();
    void print(add_cptr<char> header, add_ref<std::ostream> str, add_ref<LayoutManager> lm, bool sorted = false) const;

    struct FieldDesc {
        uint32_t Bindings::* field;
        uint32_t        layout;
        add_cptr<char> bindingName;
        add_cptr<char> name;
    };
    static constexpr FieldDesc fields[]{
          { &Bindings::tlas1,          0, "TLAS_1",         "tlas1" }
        , { &Bindings::sto,            1, "SUMMARY_BUFFER", "sto" }
        , { &Bindings::tex_standalone, 2, "TEX_STANDALONE", "tex_standalone" }
        , { &Bindings::img_standalone, 3, "IMG_STANDALONE", "img_standalone" }
        , { &Bindings::tex_array,      4, "TEX_ARRAY",      "tex_array" }
        , { &Bindings::img_array,      5, "IMG_ARRAY",      "img_array" }
        , { &Bindings::buffers1,       6, "BUFFERS_1",      "buffers1" }
        , { &Bindings::buffers2,       7, "BUFFERS_2",      "buffers2" }
        , { &Bindings::buffers3,       8, "BUFFERS_3",      "buffers3" }
        , { &Bindings::buffers4,       9, "BUFFERS_4",      "buffers4" }
        , { &Bindings::tlas2,         10, "TLAS_2",         "tlas2" }
        , { &Bindings::i2d_standalone,11, "I2D_STANDALONE", "i2d_standalone" }
        , { &Bindings::i2d_array,     12, "I2D_ARRAY",      "i2d_array" }
    };
    static constexpr std::size_t fieldCount = std::size(fields);
    std::string getPreamble() const;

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
        };
        Offsets getOffsets(add_cref<std::vector<LayoutManager::HeapOffset>> offsets) const {
            return Offsets(offsets, bindings);
        }
    };
    HeapBindings getHeapBindings(LayoutManager& lm) const;
};

ZShaderModule genShader (
    ZDevice device,
    add_cref<std::string> fileName,
    add_cref<Bindings> bindings,
    add_cref<Params> params)
{
    //add_cref<GlobalAppFlags> gf = getGlobalAppFlags();
    ProgramCollection programs(device, params.assets);
    programs.addFromFile(VK_SHADER_STAGE_COMPUTE_BIT, fileName, {}, bindings.getPreamble());
    programs.buildAndVerify(Version(1, 4), Version(1, 4), true, true, (false == params.noBuildAlways));
    return programs.getShader(VK_SHADER_STAGE_COMPUTE_BIT);
}

using SBTShaderGroup = RTShaderCollection::SBTShaderGroup;
std::vector<ZShaderModule> genRayTracingShaders(
    ZDevice device,
    add_cref<Bindings> bindings,
    add_cref<Params> params,
    SBTShaderGroup group, SBTShaderGroup hitGroup)
{
    RTShaderCollection coll(device, params.assets);

    const std::string preamble = bindings.getPreamble();

    const std::string rgen  = params.bindless
                                ? "texel_heap.rgen"
                                : params.read_as_sizeof
                                    ? "read_as_sizeof.rgen.spvasm"
                                    : "texel_set.rgen";
    const std::string rchit = params.bindless ? "texel_heap.rchit" : "texel_set.rchit";
    const std::string rmiss = params.bindless ? "texel_heap.rmiss" : "texel_set.rmiss";

    coll.addFromFile(group, VK_SHADER_STAGE_RAYGEN_BIT_KHR, rgen, {}, preamble);
    coll.addFromFile(group, hitGroup, VK_SHADER_STAGE_CLOSEST_HIT_BIT_KHR, rchit, {}, preamble);
    coll.addFromFile(group, VK_SHADER_STAGE_MISS_BIT_KHR, rmiss, {}, preamble);

    coll.buildAndVerify(Version(1, 4), Version(1, 4), true, true, (false == params.noBuildAlways));

    return coll.getAllShaders();
}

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
    , i2d_standalone(INVALID_UINT32)
    , i2d_array     (INVALID_UINT32)
{
}

std::string Bindings::getPreamble () const
{
    std::ostringstream os;
    for (add_cref<FieldDesc> fd : fields) {
        os << "-D" << fd.bindingName << "=" << this->*fd.field << ' ';
    }
    return os.str();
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
    const ZBufferUsageFlags setUsage(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT);
    const ZBufferUsageFlags bufUsage = heap ? heapUsage : setUsage;
    const ZImageUsageFlags imgUsage(VK_IMAGE_USAGE_STORAGE_BIT);

    ZBuffer sto = createBuffer<uint32_t>(device, 256, bufUsage);
    ZBuffer tlas_data = createBuffer<uint32_t>(device, lanes + Bindings::fieldCount, bufUsage);
    ZBuffer tlases = createBuffer<VkDeviceAddress /*VkAccelerationStructureKHR*/>(device, 3, bufUsage);
    ZTexelBuffer<VK_FORMAT_R32G32B32_UINT> tex_standalone(device, false, lanes, bufUsage);
    ZTexelBuffer<VK_FORMAT_R32G32_UINT> img_standalone(device, true, lanes, bufUsage);

    std::vector<ZTexelBuffer<VK_FORMAT_R32G32B32_UINT>> tex_array;
    tex_array.reserve(lanes);

    std::vector<ZTexelBuffer<VK_FORMAT_R32G32_UINT>> img_array;
    img_array.reserve(lanes);

    std::vector<ZBuffer> buffers1; buffers1.reserve(lanes);
    std::vector<ZBuffer> buffers2; buffers2.reserve(lanes);
    std::vector<ZBuffer> buffers3; buffers3.reserve(lanes);
    std::vector<ZBuffer> buffers4; buffers4.reserve(lanes);
    
    ZImage image2d_standalone = createImage(device, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_TYPE_2D,
                                            lanes, lanes, imgUsage);
    ZImageView i2d_standalone = createImageView(image2d_standalone);

    std::vector<ZImage> image2d_array; image2d_array.reserve(lanes);
    std::vector<ZImageView> i2d_array; i2d_array.reserve(lanes);

    for (uint32_t i = 0; i < lanes; ++i)
    {
        tex_array.emplace_back(false, lanes, bufUsage);
        img_array.emplace_back(true, lanes, bufUsage);
        buffers1.push_back(createBuffer<UVec4>(device, lanes, bufUsage));
        buffers2.push_back(createBuffer<UVec4>(device, lanes, bufUsage));
        buffers3.push_back(createBuffer<UVec4>(device, lanes, bufUsage));
        buffers4.push_back(createBuffer<UVec4>(device, lanes, bufUsage));

        image2d_array.push_back(createImage(device, VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_TYPE_2D,
                                            lanes, lanes, imgUsage));
        i2d_array.push_back(createImageView(image2d_array.back()));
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
    b.i2d_standalone    = lm.addBinding(i2d_standalone, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_IMAGE_LAYOUT_GENERAL);
    b.i2d_array         = lm.addArrayBinding(i2d_array, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_IMAGE_LAYOUT_GENERAL);

    ASSERTION(params.raytracing == false || tlas.has_handle());
    b.tlas2             = params.raytracing ? lm.addBinding(tlas, rtShaderFlags) : INVALID_UINT32;

    return b;
}

void populateDescriptors(add_ref<LayoutManager> lm, add_cref<Bindings> b, uint32_t lanes,
    ZTopAccelerationStructure tlas = {})
{
    UNREF(tlas);

    if (b.sto != INVALID_UINT32) {
        std::vector<uint32_t> stoData(lanes);
        iotav(stoData, 17u, 0u);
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

                auto k = (lanes * 4u) * (ib * lanes + lane);

                iotav(bufferData, k);
                lm.writeBinding(bb, bufferData, rw);
            }
        }
        std::cout << '\n';
    }

    {
        std::vector<UVec2> imgData(lanes);
        if (b.img_standalone != INVALID_UINT32) {
            iotav(imgData, b.img_standalone_init);
            lm.writeBinding(b.img_standalone, imgData);
        }

        if (b.img_array != INVALID_UINT32) {
            for (uint32_t i = 0; i < lanes; ++i) {
                iotav(imgData, i * lanes + b.img_array_init, 0u);
                LayoutManager::BindingRW rw;
                rw.descriptorArrayElement = i;
                lm.writeBinding(b.img_array, imgData, rw);
            }
        }
    }

    {
        std::vector<UVec3> texData(lanes);
        if (b.tex_standalone != INVALID_UINT32) {
            iotav(texData, b.tex_standalone_init);
            lm.writeBinding(b.tex_standalone, texData);
        }

        if (b.tex_array != INVALID_UINT32) {
            for (uint32_t i = 0; i < lanes; ++i) {
                iotav(texData, i * lanes + b.tex_array_init, 4u);
                LayoutManager::BindingRW rw;
                rw.descriptorArrayElement = i;
                lm.writeBinding(b.tex_array, texData, rw);
            }
        }
    }

    {
        std::vector<UVec4> i2dData(lanes * lanes);
        if (b.i2d_standalone != INVALID_UINT32)
        {
            iotav(i2dData, b.img_standalone_init);
            lm.writeBinding(b.i2d_standalone, i2dData);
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

template<class CntA, class CntB, class Comparer> size_t
compareData(const std::vector<CntA>& a, const std::vector<CntB>& b, Comparer && cmp)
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
    }

    std::vector<UVec3> refTexData(params.lanes), texData;
    std::vector<UVec2> refImgData(params.lanes), imgData;

    /*
    uint   y_tex_standalone = texelFetch(tex_standalone, lane).y;
    uvec2 zx_tex_standalone = texelFetch(tex_standalone, lane).zx;
    uvec2 yx_img_standalone = imageLoad(img_standalone, lane).yx;
    uvec2 store = uvec2(zx_tex_standalone.x + yx_img_standalone.x, zx_tex_standalone.y + yx_img_standalone.y);
    imageStore(img_standalone, lane, uvec4(store, y_tex_standalone, y_tex_standalone * 2));
    */
    /*
    iotav(refTexData, b.tex_standalone_init);
    lm.readBinding(b.tex_standalone, texData);
    if (auto diff = compareData(texData, refTexData); diff < params.lanes)
    {
        std::cout << "Test that tex_standalone=" << b.tex_standalone
            << " is unchanged failed at " << diff << std::endl;
        return 1;
    }
    iotav(refImgData, b.img_standalone_init);
    lm.readBinding(b.img_standalone, imgData);
    for (uint32_t k = 0; k < params.lanes; ++k)
    {
        uint32_t  y_tex_standalone = texData[k].y();
        UVec2    zx_tex_standalone = texData[k].swizzle(2, 0);
        UVec2    yx_img_standalone = refImgData[k].swizzle(1, 0);
        auto store = UVec2(zx_tex_standalone.x() + yx_img_standalone.x(), zx_tex_standalone.y() + yx_img_standalone.y());
        if (store != imgData[k]) {
            std::cout << "Test tex_standalone(binding=" << b.tex_standalone
                << ") => img_standalone(binding=" << b.img_standalone << ") "
                "failed at " << k << std::endl;
            return 1;
        }
    }
    */
    std::vector<UVec4> bufferData, bufferReferenceData(params.lanes);
    /*
    for (uint32_t lane = 0; lane < params.lanes; ++lane)
    {
        LayoutManager::BindingRW rw;
        rw.descriptorArrayElement = lane;
        lm.readBinding(b.buffers1, bufferData, rw);

        lm.readBinding(b.tex_standalone, texData);
        uint32_t y_tex_standalone = texData[lane].y();

        lm.readBinding(b.tex_array, texData, rw);
        printData("tex_array: ", texData);

        for (uint32_t k = 0; k < params.lanes; ++k)
        {
            uint32_t y_tex_array = texData[k].y();

            constexpr uint32_t incrementStep = 1;
            constexpr uint32_t incrementComponent = 1;
            iotav(bufferReferenceData,
                  UVec4(lane + 1, 1, y_tex_standalone, y_tex_array),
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
    */

    auto coord = [&](uint32_t x, uint32_t y)
    {
        return y * params.lanes + x;
    };

    LayoutManager::BindingRW rw;
    rw.descriptorArrayElement = params.lanes - 1;
    lm.readBinding(b.buffers3, bufferData);
    printData("AAA: ", bufferData);

    rw.descriptorArrayElement = 0;
    rw.srcElementIndex = coord(0, params.lanes - 1);
    rw.imageInclusiveXYelement = coord(params.lanes - 1, params.lanes - 1);

    /*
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
    */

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

[[maybe_unused]] int imageTest(add_ref<VulkanContext> ctx)
{
#ifdef SELF_TESTS
    struct LMSelfTests : public LayoutManager
    {
        static int selfTests(ZQueue q) {
            return LayoutManager::selfTests(q);
        }
    };
    return LMSelfTests::selfTests(ctx.computeQueue);
#else
    UNREF(ctx);
    return 1;
#endif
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
    if (params.raytracing)
    {
        rtShaders = genRayTracingShaders(ctx.device, bindings, params, shaderGroup0, shaderHitGroup0);
    }
    else
    {
        shader = genShader(ctx.device, "texel_set.comp", bindings, params);
    }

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

        lm.changeImageBindingLayout(bindings.i2d_array, cmd, VK_IMAGE_LAYOUT_GENERAL);
        lm.changeImageBindingLayout(bindings.i2d_standalone, cmd, VK_IMAGE_LAYOUT_GENERAL);
        commandBufferBindPipeline(cmd, pipeline);
        commandBufferPushConstants(cmd, pipelineLayout, bindings);
        if (params.raytracing)
        {
            commandBufferBuildAccelerationStructure(cmd, top, BLAS(btm), {/*otherInstances*/ }, true);
            commandBufferTraceRays(cmd, *sbt0, lanes, 1);
        }
        else
        {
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
    if (params.raytracing)
    {
        rtShaders = genRayTracingShaders(ctx.device, bindings, params, shaderGroup0, shaderHitGroup0);
    }
    else
    {
        shader = genShader(ctx.device, (params.bindless ? "texel_heap.comp" : "texel_set.comp"), bindings, params);
    }

    ZSpecEntry<uint32_t>    LANES           (lanes);
    const ZDescriptorHeapMappings mappings  = lm.getDescriptorHeapMappings();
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
    record.visible = false;
	return true;
}
