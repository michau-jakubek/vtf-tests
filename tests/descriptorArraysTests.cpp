#include "descriptorArraysTests.hpp"
#include "vtfBacktrace.hpp"
#include "vtfContext.hpp"
#include "vtfProgramCollection.hpp"
#include "vtfDSBMgr.hpp"
#include "vtfZPipeline.hpp"
#include "vtfZCommandBuffer.hpp"
#include "vtfFloat16.hpp"
#include "vtfZUtils.hpp"
#include "vtfVertexInput.hpp"
#include "demangle.hpp"
#include "vtfStructGenerator.hpp"
#include "vtfPrettyPrinter.hpp"
#include "vtf_libs_version.hpp"

#include "magic_enum.hpp"

#include <numeric>
#include <random>


namespace
{
using namespace vtf;
using namespace sg;

struct Params
{
    add_cref<std::string> assets;
    Params(add_cref<std::string> assets_) : assets(assets_) {}
    const VkDescriptorType type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bool inLiveCode = false;
    bool isArray = false;
    bool isDynamic() const;
    bool isUniform() const;
};
bool Params::isDynamic() const
{
    return (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC || type == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC);
}

bool Params::isUniform() const
{
    return (type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER || type == VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC);
}

TriLogicInt runTest(add_ref<VulkanContext> ctx, add_cref<Params> params);

TriLogicInt prepareTest(const TestRecord& record, add_ref<CommandLine> cmdLine)
{
    UNREF(cmdLine);
    add_cref<GlobalAppFlags> gf(getGlobalAppFlags());
    Params params(record.assets);

    auto onEnablingFeatures = [&](add_ref<DeviceCaps> caps)
    {
        caps.addUpdateFeatureIf(&VkPhysicalDeviceVulkan12Features::shaderStorageBufferArrayNonUniformIndexing)
            .checkSupported("shaderStorageBufferArrayNonUniformIndexing");

        caps.addUpdateFeatureIf(&VkPhysicalDeviceVulkan12Features::runtimeDescriptorArray)
            .checkSupported("runtimeDescriptorArray");

        caps.addUpdateFeatureIf(&VkPhysicalDeviceVulkan12Features::descriptorIndexing)
            .checkSupported("descriptorIndexing");
        caps.addExtension(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME).checkSupported();

        caps.addUpdateFeatureIf(&VkPhysicalDeviceVulkan12Features::bufferDeviceAddress)
            .checkSupported("bufferDeviceAddress");
        caps.addExtension(VK_KHR_BUFFER_DEVICE_ADDRESS_EXTENSION_NAME).checkSupported();

        caps.addUpdateFeatureIf(&VkPhysicalDeviceDescriptorBufferFeaturesEXT::descriptorBuffer)
            .checkSupported("descriptorBuffer");
        caps.addExtension(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME).checkSupported();
        // VVLE-SDK1.4.350.1: "VK_EXT_descriptor_buffer" -> "VK_KHR_synchronization2"
        caps.addExtension(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME).checkSupported();

        // VVLE-SDK1.4.350.1: pChain::VkPipelineCreateFlags2CreateInfo -> "VK_KHR_maintenance5"
        caps.addExtension(VK_KHR_MAINTENANCE_5_EXTENSION_NAME).checkSupported();
        // VVLE-SDK1.4.350.1: "VK_KHR_maintenance5" -> "VK_KHR_dynamic_rendering"
        caps.addExtension(VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME).checkSupported();
    };

    VulkanContext ctx(record.name, gf.layers, {}, {}, onEnablingFeatures, Version(1, 2), gf.debugPrintfEnabled);
    return runTest(ctx, params);
}

ZShaderModule genShader(ZDevice device, add_cref<Params> params)
{
    //add_cref<GlobalAppFlags> gf = getGlobalAppFlags();
    ProgramCollection programs(device, params.assets);
    programs.addFromFile(VK_SHADER_STAGE_COMPUTE_BIT, "buffers_set.comp");
    programs.buildAndVerify(Version(1, 3), Version(1, 3), true, true, true);
    return programs.getShader(VK_SHADER_STAGE_COMPUTE_BIT);
}

size_t calcMapReservedSize(size_t count)
{
    uint32_t i = 1u, j = i;
    while (i < count) i += j++;
    return j;
}
std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> genMap(uint32_t count)
{
    // const std::vector<std::tuple<uint32_t, uint32_t, uint32_t>> genMap(10) {
    //     { 0, 9, 1 },
    //     { 1, 7, 2 },
    //     { 3, 4, 3 },
    //     { 6, 0, 4 },
    // };

    routine_res_t<decltype(genMap)> map;
    if (count < 2) return map;
    for (uint32_t i = 1, consumed = 0; consumed < count; ++i)
    {
        const uint32_t remaining = count - consumed;
        const uint32_t actual_count = std::min(i, remaining);

        map.emplace_back(consumed, (remaining - actual_count), actual_count);
        consumed += actual_count;
    }
    const auto calculatedSize = calcMapReservedSize(count);
    ASSERTMSG(map.size() <= calculatedSize, map.size(), " <= ", calculatedSize, " for ", count);
    return map;
}
enum class MapMode { None = 0, Read = 1, Write = 2, ReadWrite = 3 };
using Map = routine_res_t<decltype(genMap)>;
using MapElem = collection_element_t<Map>;
bool testBinding1(add_ref<LayoutManager> lm, uint32_t binding, uint32_t arrayElement,
                 size_t count, add_cref<Map> map, uint32_t seed, MapMode mm)
{
    using namespace magic_enum::bitwise_operators;

    LayoutManager::BindingRW rw;
    std::vector<uint32_t> source(count), result(count, 0);
    std::iota(source.begin(), source.end(), seed);
    if ((mm & MapMode::Write) != MapMode::None)
    {
        for (add_cref<MapElem> m : map)
        {
            rw.descriptorArrayElement = arrayElement;
            rw.srcElementIndex = std::get<0>(m);
            rw.dstElementIndex = std::get<1>(m);
            rw.requestedElementCount = std::get<2>(m);
            lm.writeBinding(binding, source, rw);
        }
    }
    if ((mm & MapMode::Read) != MapMode::None)
    {
        for (add_cref<MapElem> m : map)
        {
            rw.descriptorArrayElement = arrayElement;
            rw.srcElementIndex = std::get<1>(m);
            rw.dstElementIndex = std::get<0>(m);
            rw.requestedElementCount = std::get<2>(m);
            lm.readBinding(binding, result, rw);
        }
        return source == result;
    }
    return false;
}
bool testBinding2(add_ref<LayoutManager> lm, uint32_t binding, uint32_t arrayElement,
                 size_t count, add_cref<Map> map, uint32_t writeSeed, uint32_t readSeed, MapMode mm)
{
    using namespace magic_enum::bitwise_operators;

    LayoutManager::BindingRW rw;
    std::vector<uint32_t> source, result;
    const size_t reserveSize = calcMapReservedSize(count);
    source.reserve(reserveSize);
    result.reserve(reserveSize);

    if ((mm & MapMode::Write) != MapMode::None)
    {
        for (add_cref<MapElem> m : map)
        {
            source.resize(std::get<2>(m));
            std::iota(source.begin(), source.end(), writeSeed + std::get<0>(m));

            rw.descriptorArrayElement = arrayElement;
            rw.srcElementIndex = 0u;
            rw.dstElementIndex = std::get<1>(m);
            rw.requestedElementCount = std::get<2>(m);
            lm.writeBinding(binding, source, rw);
        }
    }
    if ((mm & MapMode::Read) != MapMode::None)
    {
        std::vector<int> verdict(map.size(), 0);
        for (auto begin = map.begin(), m = begin; m != map.end(); ++m)
        {
            const auto requestedElementCount = std::get<2>(*m);
            const auto i = make_unsigned(std::distance(begin, m));

            rw.descriptorArrayElement = arrayElement;
            rw.srcElementIndex = std::get<1>(*m);
            rw.dstElementIndex = 0u;
            rw.requestedElementCount = requestedElementCount;
            lm.readBinding(binding, result, rw);

            source.resize(requestedElementCount);
            std::iota(source.begin(), source.end(), readSeed + std::get<0>(*m));

            using limit_t = std::iterator_traits<decltype(source.begin())>::difference_type;
            const size_t limit = std::min({source.size(), result.size(), size_t(requestedElementCount)});
            verdict[i] = std::equal(
                source.begin(), std::next(source.begin(), (limit_t)limit),
                result.begin(), std::next(result.begin(), (limit_t)limit)) ? 1 : 0;
        }
        return std::all_of(verdict.begin(), verdict.end(), [](auto x){ return x == 1; });
    }
    return false;
}

bool testBuffer(ZBuffer b, size_t count, add_cref<Map> map, uint32_t seed, MapMode mm)
{
    using namespace magic_enum::bitwise_operators;

    size_t size = sizeof(uint32_t);
    std::vector<uint32_t> source(count), result(count, 0);
    std::iota(source.begin(), source.end(), seed);
    if ((mm & MapMode::Write) != MapMode::None)
    {
        for (add_cref<std::tuple<uint32_t, uint32_t, uint32_t>> m : map)
        {
            bufferWriteData(b, (const uint8_t*)source.data(), std::get<0>(m), std::get<1>(m), size, count, std::get<2>(m), 0);
        }
    }
    if ((mm & MapMode::Read) != MapMode::None)
    {
        for (add_cref<std::tuple<uint32_t, uint32_t, uint32_t>> m : map)
        {
            bufferReadData(b, (uint8_t*)result.data(), std::get<0>(m), std::get<1>(m), size, count, std::get<2>(m), 0);
        }
        return source == result;
    }
    return false;
}
bool call_testBuffer(ZDevice d)
{
    constexpr uint32_t count = 1000;
    routine_res_t<decltype(genMap)> map = genMap(count);
    ZBuffer b = createBuffer<uint32_t>(d, count);
    const bool testBufferResult = testBuffer(b, count, map, 137, MapMode::ReadWrite);

    const VkShaderStageFlags stage          = VK_SHADER_STAGE_COMPUTE_BIT;
    LayoutManager           lm              (d);

    ZBuffer b1 = createBuffer<uint32_t>(d, count);
    ZBuffer b2 = createBuffer<uint32_t>(d, count);
    ZBuffer b3 = createBuffer<uint32_t>(d, count);
    ZBuffer b4 = createBuffer<uint32_t>(d, count);
    ZBuffer bs[] { b1, b2, b3, b4 };
    ZBuffer ba = lm.createArrayBuffer<uint32_t[count]>(4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

    lm.addArrayBinding({b1,b2,b3,b4}, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    lm.addArrayBinding(ba, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 4, 0, stage);
    ZDescriptorSetLayout	dsLayout        = lm.createDescriptorSetLayout();

    std::array<bool, 16> testBindingResults{};
    for (uint32_t arrayElement = 0; arrayElement < 4; ++arrayElement)
    {
        const uint32_t seed = ((arrayElement + 1) * 13 + 17);
        testBindingResults[arrayElement * 3 + 0] = testBinding1(lm, 0, arrayElement, count, map, seed, MapMode::ReadWrite);
        testBindingResults[arrayElement * 3 + 1] = testBinding2(lm, 0, arrayElement, count, map, seed, seed, MapMode::ReadWrite);
        testBindingResults[arrayElement * 3 + 2] = testBuffer(bs[arrayElement], count, map, seed, MapMode::Read);
        testBindingResults[12 + arrayElement] = testBinding2(lm, 1, arrayElement, count, map, 297, 297, MapMode::ReadWrite);
    }

    return testBufferResult && std::all_of(testBindingResults.begin(), testBindingResults.end(),
                                           [](auto x) { return x; });
}

bool call_testDescriptorSetArrays(ZDevice device, ZQueue queue, add_cref<Params> params)
{
    constexpr uint32_t descriptorLength = 1000;
    constexpr uint32_t descriptorCount = 11;
    routine_res_t<decltype(genMap)> map = genMap(descriptorLength);

    constexpr uint32_t WG_X_SIZE_VAL = 64;
    constexpr uint32_t WG_X_SIZE_IDX = 100;
    const VkShaderStageFlags stage          = VK_SHADER_STAGE_COMPUTE_BIT;
    ZShaderModule			shader          = genShader(device, params);
    LayoutManager           lm              (device);

    ZBuffer statBuffer = createBuffer<uint32_t>(device, 16);

    std::vector<ZBuffer> isolateBuffers;
    isolateBuffers.reserve(descriptorCount);
    for (uint32_t i = 0; i < descriptorCount; ++i)
        isolateBuffers.push_back(createBuffer<uint32_t>(device, descriptorLength));
    ZBuffer accumulatedBuffer = lm.createArrayBuffer<uint32_t[descriptorLength]>(descriptorCount, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

    const uint32_t statBinging = lm.addBinding(statBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    const uint32_t isolateBinding = lm.addArrayBinding(isolateBuffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    const uint32_t accumulateBinding = lm.addArrayBinding(accumulatedBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount, 0, stage);
    MULTI_UNREF(statBinging, isolateBinding, accumulateBinding);
    ZDescriptorSetLayout	dsLayout        = lm.createDescriptorSetLayout();
    struct PC {
        uint32_t copyDirection; // value is used as bindding as source to copy from
        uint32_t descriptorLength;
    };
    ZPipelineLayout			pipelineLayout  = lm.createPipelineLayout({ dsLayout }, ZPushRange<PC>(stage));
    ZSpecEntry<uint32_t>    WG_X_SIZE       (WG_X_SIZE_VAL, WG_X_SIZE_IDX);
    ZSpecEntry<uint32_t>    DATA_SIZE       (descriptorLength, 200);
    ZSpecEntry<uint32_t>    BUFFER_COUNT    (descriptorCount, 300);
    ZPipeline				pipeline        = createComputePipeline(shader, pipelineLayout,
                                               WG_X_SIZE, DATA_SIZE, BUFFER_COUNT);

    std::vector<int> testBufferResults(descriptorCount, 0);

    auto calcSeed = [](uint32_t arrayElement) { return ((arrayElement + 1) * 13 + 17); };

    //////////////////////////////////////////////////////////////
    //////////////////// Binding 0 -> Binding 1 //////////////////
    //////////////////////////////////////////////////////////////

    for (uint32_t arrayElement = 0; arrayElement < descriptorCount; ++arrayElement)
    {
        const uint32_t writeSeed = calcSeed(arrayElement);
        const uint32_t readSeed = 0;
        testBinding2(lm, isolateBinding, arrayElement, descriptorLength, map, writeSeed, readSeed, MapMode::Write);
    }

    {
        const PC iso2acc { VK_FALSE, descriptorLength };

        OneShotCommandBuffer cmd(device, queue);
        commandBufferBindPipeline(cmd, pipeline);
        commandBufferPushConstants(cmd, pipelineLayout, iso2acc);
        commandBufferDispatch(cmd, UVec3(descriptorCount, 1u, 1u));
    }

    for (uint32_t arrayElement = 0; arrayElement < descriptorCount; ++arrayElement)
    {
        const uint32_t writeSeed = calcSeed(arrayElement);
        const uint32_t readSeed = writeSeed + 1u;
        testBufferResults[arrayElement] =
            testBinding2(lm, accumulateBinding, arrayElement, descriptorLength, map, writeSeed, readSeed, MapMode::Read) ? 1 : 0;
    }

    const bool result0 = std::all_of(testBufferResults.begin(), testBufferResults.end(),
                                           [](auto x) { return x; });

    //////////////////////////////////////////////////////////////
    //////////////////// Binding 0 -> Binding 1 //////////////////
    //////////////////////////////////////////////////////////////

    {
        const PC acc2iso { VK_TRUE, descriptorLength };
        std::fill(testBufferResults.begin(), testBufferResults.end(), 0);

        OneShotCommandBuffer cmd(device, queue);
        commandBufferBindPipeline(cmd, pipeline);
        commandBufferPushConstants(cmd, pipelineLayout, acc2iso);
        commandBufferDispatch(cmd, UVec3(descriptorCount, 1u, 1u));
    }

    for (uint32_t arrayElement = 0; arrayElement < descriptorCount; ++arrayElement)
    {
        const uint32_t writeSeed = calcSeed(arrayElement) + 1u;
        const uint32_t readSeed = writeSeed + 1u;
        testBufferResults[arrayElement] =
            testBinding2(lm, isolateBinding, arrayElement, descriptorLength, map, writeSeed, readSeed, MapMode::Read) ? 1 : 0;
    }

    const bool result1 = std::all_of(testBufferResults.begin(), testBufferResults.end(),
                                     [](auto x) { return x; });

    std::vector<uint32_t> statData;
    LayoutManager::BindingRW statRW;
    statRW.requestedElementCount = 4;
    lm.readBinding(statBinging, statData, statRW);
    for (auto statValue : statData)
        std::cout << statValue << ' ';
    std::cout << std::endl;

    return result0 && result1;
}

bool call_testDescriptorBufferArrays(ZDevice device, ZQueue queue, add_cref<Params> params)
{
    constexpr uint32_t descriptorLength = 1000;
    constexpr uint32_t descriptorCount = 11;
    routine_res_t<decltype(genMap)> map = genMap(descriptorLength);

    constexpr uint32_t WG_X_SIZE_VAL = 64;
    constexpr uint32_t WG_X_SIZE_IDX = 100;
    const VkShaderStageFlags stage          = VK_SHADER_STAGE_COMPUTE_BIT;
    ZShaderModule			shader          = genShader(device, params);
    LayoutManager           lm              (device);

    ZBufferUsageFlags usage = ZBufferUsageFlags(VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                                VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT);

    ZBuffer statBuffer = createBuffer<uint32_t>(device, 16, usage);

    std::vector<ZBuffer> isolateBuffers;
    isolateBuffers.reserve(descriptorCount);
    for (uint32_t i = 0; i < descriptorCount; ++i)
        isolateBuffers.push_back(createBuffer<uint32_t>(device, descriptorLength, usage));
    ZBuffer accumulatedBuffer = lm.createArrayBuffer<uint32_t[descriptorLength]>(
                                    descriptorCount, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, usage);

    const uint32_t statBinging = lm.addBinding(statBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    const uint32_t isolateBinding = lm.addArrayBinding(isolateBuffers, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    const uint32_t accumulateBinding = lm.addArrayBinding(accumulatedBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, descriptorCount, 0, stage);
    MULTI_UNREF(statBinging, isolateBinding, accumulateBinding);
    ZDescriptorSetLayout	dsLayout        = lm.createDescriptorSetLayout(false, VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT);
    struct PC {
        uint32_t copyDirection; // value is used as bindding as source to copy from
        uint32_t descriptorLength;
    };
    ZBuffer                 descBuffer      = lm.createDescriptorBuffer(dsLayout);
    ZPipelineLayout			pipelineLayout  = lm.createPipelineLayout({ dsLayout }, ZPushRange<PC>(stage));
    ZSpecEntry<uint32_t>    WG_X_SIZE       (WG_X_SIZE_VAL, WG_X_SIZE_IDX);
    ZSpecEntry<uint32_t>    DATA_SIZE       (descriptorLength, 200);
    ZSpecEntry<uint32_t>    BUFFER_COUNT    (descriptorCount, 300);
    ZPipeline				pipeline        = createComputePipeline(shader, pipelineLayout,
                                               WG_X_SIZE, DATA_SIZE, BUFFER_COUNT);

    std::vector<int> testBufferResults(descriptorCount, 0);

    auto calcSeed = [](uint32_t arrayElement) { return ((arrayElement + 1) * 13 + 17); };

    //////////////////////////////////////////////////////////////
    //////////////////// Binding 0 -> Binding 1 //////////////////
    //////////////////////////////////////////////////////////////

    for (uint32_t arrayElement = 0; arrayElement < descriptorCount; ++arrayElement)
    {
        const uint32_t writeSeed = calcSeed(arrayElement);
        const uint32_t readSeed = 0;
        testBinding2(lm, isolateBinding, arrayElement, descriptorLength, map, writeSeed, readSeed, MapMode::Write);
    }

    {
        const PC iso2acc { VK_FALSE, descriptorLength };

        OneShotCommandBuffer cmd(device, queue);
        commandBufferBindPipeline(cmd, pipeline);
        commandBufferBindDescriptorBuffers(cmd, pipeline, { descBuffer });
        commandBufferPushConstants(cmd, pipelineLayout, iso2acc);
        commandBufferDispatch(cmd, UVec3(descriptorCount, 1u, 1u));
    }

    for (uint32_t arrayElement = 0; arrayElement < descriptorCount; ++arrayElement)
    {
        const uint32_t writeSeed = calcSeed(arrayElement);
        const uint32_t readSeed = writeSeed + 1u;
        testBufferResults[arrayElement] =
            testBinding2(lm, accumulateBinding, arrayElement, descriptorLength, map, writeSeed, readSeed, MapMode::Read) ? 1 : 0;
    }

    const bool result0 = std::all_of(testBufferResults.begin(), testBufferResults.end(),
                                     [](auto x) { return x; });

    //////////////////////////////////////////////////////////////
    //////////////////// Binding 0 -> Binding 1 //////////////////
    //////////////////////////////////////////////////////////////

    {
        const PC acc2iso { VK_TRUE, descriptorLength };
        std::fill(testBufferResults.begin(), testBufferResults.end(), 0);

        OneShotCommandBuffer cmd(device, queue);
        commandBufferBindPipeline(cmd, pipeline);
        commandBufferBindDescriptorBuffers(cmd, pipeline, { descBuffer });
        commandBufferPushConstants(cmd, pipelineLayout, acc2iso);
        commandBufferDispatch(cmd, UVec3(descriptorCount, 1u, 1u));
    }

    for (uint32_t arrayElement = 0; arrayElement < descriptorCount; ++arrayElement)
    {
        const uint32_t writeSeed = calcSeed(arrayElement) + 1u;
        const uint32_t readSeed = writeSeed + 1u;
        testBufferResults[arrayElement] =
            testBinding2(lm, isolateBinding, arrayElement, descriptorLength, map, writeSeed, readSeed, MapMode::Read) ? 1 : 0;
    }

    const bool result1 = std::all_of(testBufferResults.begin(), testBufferResults.end(),
                                     [](auto x) { return x; });

    std::vector<uint32_t> statData;
    LayoutManager::BindingRW statRW;
    statRW.requestedElementCount = 4;
    lm.readBinding(statBinging, statData, statRW);
    for (auto statValue : statData)
        std::cout << statValue << ' ';
    std::cout << std::endl;

    return result0 && result1;
}

TriLogicInt runTest (add_ref<VulkanContext> ctx, add_cref<Params> params)
{
    call_testBuffer(ctx.device);
    const bool res1 = call_testDescriptorSetArrays(ctx.device, ctx.computeQueue, params);
    const bool res2 = call_testDescriptorBufferArrays(ctx.device, ctx.computeQueue, params);

    return res1 && res2 ? 0 : 1;
}

} // unnamed namespace

template<> struct TestRecorder<DESCRIPTOR_ARRAYS>
{
	static bool record(TestRecord&);
};
bool TestRecorder<DESCRIPTOR_ARRAYS>::record(TestRecord& record)
{
    record.name = "descriptor_arrays";
	record.call = &prepareTest;
	return true;
}
