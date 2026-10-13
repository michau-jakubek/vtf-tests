#include "heapMappingsTests.hpp"
#include "vtfBacktrace.hpp"
#include "vtfCommandLine.hpp"
#include "vtfContext.hpp"
#include "vtfProgramCollection.hpp"
#include "vtfDSBMgr.hpp"
#include "vtfZPipeline.hpp"
#include "vtfZCommandBuffer.hpp"
#include "vtfZUtils.hpp"
#include "vtfTemplateUtils.hpp"
#include "vtfIotaUtils.hpp"
#include "vtfMatrix.hpp"

namespace
{
using namespace vtf;

struct Params
{
    add_cref<std::string> assets;
    uint32_t heapOffset = 0;
    VkDescriptorMappingSourceEXT source = VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT;
    std::string sourceString = "constant_offset";
    bool noBuildAlways = false;
    bool heap = false;
    Params(add_cref<std::string> assets_);
    static OptionParser<Params> getParser(add_ref<Params>);
};
Params::Params(add_cref<std::string> assets_)
    : assets(assets_)
{
}
constexpr Option optionHeap{ "--heap", 0 };
constexpr Option optionHeapOffset{ "-heap-offset" , 1 };
constexpr Option optionSourceString{ "-source", 1 };
OptionParser<Params> Params::getParser(add_ref<Params> p)
{
    OptionParser<Params> op(p);

    op.addOption(&Params::heap, optionHeap,
        "descriptor heap mapping mode, default is legacy descriptor set", { p.heap });
    op.addOption(&Params::heapOffset, optionHeapOffset,
        "descriptor heap offset - it is rounded up to slot sdride", { p.heapOffset });
    op.addOption(&Params::sourceString, optionSourceString,
        "mapping source, possible values: "
        "constant_offset, indirect_index, indirect_index_array", { p.sourceString });

    return op;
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

    std::map<std::string, VkDescriptorMappingSourceEXT> sources;
    sources.insert({ "constant_offset", VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT });
    sources.insert({ "indirect_index", VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_EXT });
    sources.insert({ "indirect_index_array", VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_INDIRECT_INDEX_ARRAY_EXT });
    if (auto source = sources.find(params.sourceString); source != sources.end())
    {
        params.source = source->second;
    }
    else
    {
        std::cerr << "Unknown source \"" << params.sourceString << "\"\n";
        std::cerr << "  Possible values:\n";
        for (source = sources.begin(); source != sources.end(); ++source)
            std::cerr << "    " << source->first << std::endl;
        return 1;
    }

    auto onEnablingFeatures = [&](add_ref<DeviceCaps> caps)
    {
        if (params.heap)
        {
            onEnablingDescriptorHeapFeatures(caps);
        }
    };

    auto printPhysicalDevice = [](ZDevice device)
    {
        ::vtf::printPhysicalDevice(device, std::cout);
        std::cout << std::endl;
    };
    VulkanContext ctx(record.name, gf.layers, {}, {}, onEnablingFeatures, Version(1, 3), gf.debugPrintfEnabled);
    printPhysicalDevice(ctx.device);

    return executeTest(ctx, params);
}

struct Bindings
{
    uint32_t raport;
    uint32_t a_buffers;
    uint32_t b_buffers;
    uint32_t c_buffers;
    uint32_t d_buffers;
    uint32_t a_images;
    uint32_t b_images;
    uint32_t c_images;
    void genPreamble(add_ref<std::ostream> str) const {
        str << " -DRAPORT=" << raport;
        str << " -DA_BUFFERS=" << a_buffers;
        str << " -DB_BUFFERS=" << b_buffers;
        str << " -DC_BUFFERS=" << c_buffers;
        str << " -DD_BUFFERS=" << d_buffers;
        str << " -DA_IMAGES=" << a_images;
        str << " -DB_IMAGES=" << b_images;
        str << " -DC_IMAGES=" << c_images;
    }
};

ZShaderModule buildProgram(ZDevice d, add_cref<Params> p, add_cref<Bindings> b)
{
    std::ostringstream preamble;
    b.genPreamble(preamble);

    ProgramCollection		programs(d, p.assets);
    const char* file = "shader.comp";
    programs.addFromFile(VK_SHADER_STAGE_COMPUTE_BIT, file, {}, preamble.str());
    programs.buildAndVerify	(Version(1,3), Version(1,3), true, false, false == p.noBuildAlways);
    ZShaderModule			shader = programs.getShader(VK_SHADER_STAGE_COMPUTE_BIT);
    return shader;
}

Bindings declareDescriptors(add_ref<LayoutManager> lm, add_cref<Params> params);
void populateDescriptors(add_ref<LayoutManager> lm, add_cref<Bindings> bx, add_cref<Params> params);
void readDescriptors(add_ref<LayoutManager> lm, add_cref<Bindings> b, add_cref<Params> params);

void executeSetPipeline(
    ZPipeline pipeline,
    add_cref<Bindings> bs,
    add_ref<LayoutManager> lm,
    add_cref<Params> params)
{
    UNREF(params);
    std::cout << "Execute " << __func__ << "(...)" << std::endl;
    OneShotCommandBuffer cmd(lm.cmdPool);
    commandBufferBindPipeline(cmd, pipeline);
    lm.changeImageBindingLayout(bs.a_images, cmd, VK_IMAGE_LAYOUT_GENERAL);
    lm.changeImageBindingLayout(bs.b_images, cmd, VK_IMAGE_LAYOUT_GENERAL);
    lm.changeImageBindingLayout(bs.c_images, cmd, VK_IMAGE_LAYOUT_GENERAL);
    commandBufferPushConstants(cmd, pipelineGetLayout(pipeline));
    commandBufferDispatch(cmd, UVec3(16, 16, 1));
}

void executeHeapPipeline(
    ZDescriptorHeapMappings mappings,
    ZPipeline pipeline,
    add_cref<Bindings> bs,
    add_ref<LayoutManager> lm,
    add_cref<Params> params)
{
    UNREF(params);
    UNREF(mappings);
    std::cout << "Execute " << __func__ << "(...)" << std::endl;
    VkDeviceAddress indexAddress = 0;
    ZBuffer	heap = lm.createDescriptorHeap(params.heapOffset);
    OneShotCommandBuffer cmd(lm.cmdPool);
    lm.changeImageBindingLayout(bs.a_images, cmd, VK_IMAGE_LAYOUT_GENERAL);
    lm.changeImageBindingLayout(bs.b_images, cmd, VK_IMAGE_LAYOUT_GENERAL);
    lm.changeImageBindingLayout(bs.c_images, cmd, VK_IMAGE_LAYOUT_GENERAL);
    if (params.source != VK_DESCRIPTOR_MAPPING_SOURCE_HEAP_WITH_CONSTANT_OFFSET_EXT)
    {
        {
            const uint32_t bc = lm.getBindingCount();
            BufferTexelAccess<uint32_t> a(mappings.getIndexBuffer(), bc);
            for (uint32_t i = 0; i < bc; ++i)
            {
                std::cout << "Binding at " << i << ", offset " << a.at(i, 0, 0) << std::endl;
            }
        }
        indexAddress = bufferGetAddress(mappings.getIndexBuffer());
        commandBufferPushData(cmd, 0, &indexAddress, sizeof(VkDeviceAddress));
    }
    commandBufferBindResourceHeap(cmd, heap);
    commandBufferBindPipeline(cmd, pipeline, false);
    commandBufferDispatch(cmd, UVec3(16, 16, 1));
}

TriLogicInt executeTest(add_ref<VulkanContext> ctx, add_cref<Params> params)
{
    const ZDistType<FullSubgroups, bool>	fullSubgroups(false);
    const ZDistType<Flags2, VkPipelineCreateFlags2> flags = VK_PIPELINE_CREATE_2_DESCRIPTOR_HEAP_BIT_EXT;

    ZSpecializationInfo specInfo;

    ZCommandPool    cmdPool		= createCommandPool(ctx.device, ctx.computeQueue);
    LayoutManager	lm			(ctx.device, cmdPool);
    const Bindings	bindings	= declareDescriptors(lm, params);
    ZShaderModule	shader		= buildProgram(ctx.device, params, bindings);

    populateDescriptors(lm, bindings, params);

    if (params.heap)
    {
        const ZDescriptorHeapMappings mappings = lm.getDescriptorHeapMappings(
            VK_DESCRIPTOR_TYPE_MAX_ENUM, {}, true, 0, params.source, params.heapOffset);
        ZPipeline pipeline = createComputePipeline(shader, specInfo, mappings, flags, fullSubgroups);
        executeHeapPipeline(mappings, pipeline, bindings, lm, params);
    }
    else
    {
        ZDescriptorSetLayout    dsLayout = lm.createDescriptorSetLayout();
        ZPipelineLayout			pipelineLayout = lm.createPipelineLayout({ dsLayout });
        ZPipeline               pipeline = createComputePipeline(shader, pipelineLayout, specInfo, fullSubgroups);
        executeSetPipeline(pipeline, bindings, lm, params);
    }

    readDescriptors(lm, bindings, params);

    return 0;
}

Bindings declareDescriptors(add_ref<LayoutManager> lm, add_cref<Params> params)
{
    UNREF(params);
    const auto bufferUsage = ZBufferUsageStorageUniform + (params.heap
        ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT
        : VK_BUFFER_USAGE_STORAGE_BUFFER_BIT);
    Bindings bs;
    ZBuffer raport = createBuffer<uint32_t>(lm.device, 256, bufferUsage);
    uint32_t a_buffer_count = 10;
    uint32_t b_buffer_count = 20;
    uint32_t c_buffer_count = 30;
    uint32_t d_buffer_count = 10;
    std::vector<ZBuffer> a_buffers; a_buffers.reserve(a_buffer_count);
    std::vector<ZBuffer> b_buffers; b_buffers.reserve(b_buffer_count);
    std::vector<ZBuffer> c_buffers; c_buffers.reserve(c_buffer_count);
    std::vector<ZBuffer> d_buffers; c_buffers.reserve(d_buffer_count);
    for (uint32_t a = 0; a < a_buffer_count; ++a)
        a_buffers.push_back(createBuffer<uint32_t>(lm.device, 256, bufferUsage));
    for (uint32_t b = 0; b < b_buffer_count; ++b)
        b_buffers.push_back(createBuffer<uint32_t>(lm.device, 256, bufferUsage));
    for (uint32_t c = 0; c < c_buffer_count; ++c)
        c_buffers.push_back(createBuffer<uint32_t>(lm.device, 256, bufferUsage));
    for (uint32_t d = 0; d < d_buffer_count; ++d)
        d_buffers.push_back(createBuffer<uint32_t>(lm.device, 256, bufferUsage));
    std::vector<ZImageView> a_images, b_images, c_images;
    for (add_ptr<std::vector<ZImageView>> p : { &a_images, &b_images, &c_images })
    {
        p->reserve(10);
        for (int k = 0; k < 10; ++k)
        {
            ZImage i = createImage(lm.device, VK_FORMAT_R32_UINT, VK_IMAGE_TYPE_2D,
                16, 16, ZImageUsageFlags(VK_IMAGE_USAGE_STORAGE_BIT));
            p->push_back(createImageView(i));
        }
    }
    bs.raport = lm.addBinding(4000, raport, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bs.a_buffers = lm.addArrayBinding(3000, a_buffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bs.b_buffers = lm.addArrayBinding(2000, b_buffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bs.c_buffers = lm.addArrayBinding(1000, c_buffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bs.d_buffers = lm.addArrayBinding(5000, d_buffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);
    bs.a_images = lm.addArrayBinding(3500, a_images, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_IMAGE_LAYOUT_GENERAL);
    bs.b_images = lm.addArrayBinding(2500, b_images, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_IMAGE_LAYOUT_GENERAL);
    bs.c_images = lm.addArrayBinding(1500, c_images, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_IMAGE_LAYOUT_GENERAL);

    return bs;
}

void populateDescriptors(add_ref<LayoutManager> lm, add_cref<Bindings> bx, add_cref<Params> params)
{
    UNREF(params);
    const uint32_t a_buffer_count = lm.getBindingArrayElementCount(bx.a_buffers);
    for (uint32_t a = 0; a < a_buffer_count; ++a)
    {
        std::vector<uint32_t> a_data(lm.getBindingElementCount(bx.a_buffers, a));
        iotav(a_data, (bx.a_buffers + a * 100));
        LayoutManager::BindingRW rw;
        rw.descriptorArrayElement = a;
        lm.writeBinding(bx.a_buffers, a_data, rw);
    }

    const uint32_t b_buffer_count = lm.getBindingArrayElementCount(bx.b_buffers);
    for (uint32_t b = 0; b < b_buffer_count; ++b)
    {
        std::vector<uint32_t> b_data(lm.getBindingElementCount(bx.b_buffers, b));
        iotav(b_data, (bx.b_buffers + b * 100));
        LayoutManager::BindingRW rw;
        rw.descriptorArrayElement = b;
        lm.writeBinding(bx.b_buffers, b_data, rw);
    }

    const uint32_t c_buffer_count = lm.getBindingArrayElementCount(bx.c_buffers);
    for (uint32_t c = 0; c < c_buffer_count; ++c)
    {
        std::vector<uint32_t> c_data(lm.getBindingElementCount(bx.c_buffers, c));
        iotav(c_data, (bx.c_buffers + c * 100));
        LayoutManager::BindingRW rw;
        rw.descriptorArrayElement = c;
        lm.writeBinding(bx.c_buffers, c_data, rw);
    }
}

void readDescriptors(add_ref<LayoutManager> lm, add_cref<Bindings> b, add_cref<Params> params)
{
    std::vector<uint32_t> reference;
    LayoutManager::BindingRW rw_reference;
    rw_reference.descriptorArrayElement = 5;
    lm.readBinding(b.a_buffers, reference, rw_reference);

    std::vector<uint32_t> data;
    LayoutManager::BindingRW rw_data;
    rw_data.descriptorArrayElement = 5;
    lm.readBinding(b.d_buffers, data, rw_data);
    if (reference == data)
        std::cout << "PASS\n";
    else
        std::cout << "FAIL\n";
    iotav(data, 0u, 0u);

    lm.readBinding(b.a_images, data, rw_data);

    if (reference == data)
        std::cout << "PASS\n";
    else
    {
        std::cout << "FAIL: ";
        for (uint32_t i = 0; i < 10; ++i)
            std::cout << data[i] << ' ';
    }

    rw_reference.descriptorArrayElement = 6;
    lm.readBinding(b.b_buffers, reference, rw_reference);

    data.clear();
    rw_data.descriptorArrayElement = 6;
    rw_data.srcElementIndex = 4 * 16 + 4;
    rw_data.imageInclusiveXYelement = (4 + 7) * 16 + (4 + 7);
    lm.readBinding(b.b_images, data, rw_data);

    std::vector<uint32_t> tile;
    naive_matrix::getTileMatrix<uint32_t>(reference, 16, 4, 4, 8, 8, tile);
    if (tile == data)
        std::cout << "PASS\n";
    else
    {
        std::cout << "DATA: ";
        for (uint32_t i = 0; i < 10; ++i)
            std::cout << data[i] << ' ';
        std::cout << std::endl;
        std::cout << "TILE: ";
        for (uint32_t i = 0; i < 10; ++i)
            std::cout << tile[i] << ' ';
        std::cout << std::endl;
    }

    UNREF(params);
    std::vector<uint32_t> rap;
    lm.readBinding(b.raport, rap);
    for (uint32_t x = 0; x < 10; ++x)
        std::cout << rap[x] << ' ';
    std::cout << std::endl;
}

} // unknown namespace

template<> struct TestRecorder<HEAP_MAPPINGS>
{
	static bool record (TestRecord&);
};
bool TestRecorder<HEAP_MAPPINGS>::record (TestRecord& record)
{
	record.name = "heap_mappings";
    record.call = &prepareTest;
	return true;
}
