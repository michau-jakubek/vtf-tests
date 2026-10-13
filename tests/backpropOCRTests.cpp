#include "backpropOCRTests.hpp"
#include "vtfBacktrace.hpp"
#include "vtfContext.hpp"
#include "vtfProgramCollection.hpp"
#include "vtfDSBMgr.hpp"
#include "vtfZPipeline.hpp"
#include "vtfZCommandBuffer.hpp"
#include "vtfFloat16.hpp"
#include "vtfZUtils.hpp"
#include "vtfVertexInput.hpp"
#include <numeric>
#include <random>
#include "demangle.hpp"
#include "vtfStructGenerator.hpp"
#include "vtfPrettyPrinter.hpp"

#ifdef VTF_LIBS_VERSION_ENABLED
#include "vtf_libs_version.hpp"
#endif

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
};

TriLogicInt runTest(add_ref<VulkanContext> ctx, add_cref<Params> params);

TriLogicInt prepareTest(const TestRecord& record, add_ref<CommandLine> cmdLine)
{
    UNREF(cmdLine);
    add_cref<GlobalAppFlags> gf(getGlobalAppFlags());
    Params params(record.assets);

    auto onEnablingFeatures = [&](add_ref<DeviceCaps> caps)
    {
        UNREF(caps);
    };

    VulkanContext ctx(record.name, gf.layers, {}, {}, onEnablingFeatures, Version(1, 3), gf.debugPrintfEnabled);
    return runTest(ctx, params);
}

ZShaderModule genShader(ZDevice device, add_cref<Params> params)
{
    //add_cref<GlobalAppFlags> gf = getGlobalAppFlags();
    ProgramCollection programs(device, params.assets);
    programs.addFromFile(VK_SHADER_STAGE_COMPUTE_BIT, "shader1.comp");
    programs.buildAndVerify(Version(1, 3), Version(1, 3), true, true, true);
    return programs.getShader(VK_SHADER_STAGE_COMPUTE_BIT);
}

struct LayerConfig {
    uint32_t numInputs;
    uint32_t numOutputs;
};

// Funkcja pomocnicza do generowania losowych wag (Inicjalizacja He/Xavier)
// Małe wartości zapobiegają eksplozji gradientów na starcie.
std::vector<float> generateRandomWeights(uint32_t inputs, uint32_t outputs) {
    std::vector<float> weights(inputs * outputs);
    std::default_random_engine generator(1337); // Stały seed dla powtarzalności testów
    // Rozkład normalny dopasowany do aktywacji ReLU
    std::normal_distribution<float> distribution(0.0f, std::sqrt(2.0f / (float)inputs));

    std::generate(weights.begin(), weights.end(), [&]() { return distribution(generator); });
    return weights;
}


TriLogicInt runTest (add_ref<VulkanContext> ctx, add_cref<Params> params)
{
    const VkShaderStageFlags stage          = VK_SHADER_STAGE_COMPUTE_BIT;
    ZShaderModule			shader          = genShader(ctx.device, params);

    const LayerConfig layer1 { 784, 64 };
    const LayerConfig layer2 { 64, 10 };

    ZBuffer inputsBuffer = createBuffer<float>(ctx.device, layer1.numInputs);
    ZBuffer weights1Buffer = createBuffer<float>(ctx.device, (layer1.numInputs * layer1.numOutputs));
    ZBuffer biases1Buffer = createBuffer<float>(ctx.device, layer1.numOutputs);
    ZBuffer weights2Buffer = createBuffer<float>(ctx.device, (layer2.numInputs * layer2.numOutputs));
    ZBuffer biases2Buffer = createBuffer<float>(ctx.device, layer2.numOutputs);
    ZBuffer outputsBuffer = createBuffer<float>(ctx.device, layer2.numOutputs);

    LayoutManager           lm              (ctx.device, ctx.computeQueue);
    const uint32_t inputsBinding = lm.addBinding(inputsBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    const uint32_t weights1Binding = lm.addBinding(weights1Buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    const uint32_t biases1Binding = lm.addBinding(biases1Buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    const uint32_t weights2Binding = lm.addBinding(weights2Buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    const uint32_t biases2Binding = lm.addBinding(biases2Buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);
    const uint32_t outputsBinding = lm.addBinding(outputsBuffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, stage);

    ZDescriptorSetLayout	dsLayout        = lm.createDescriptorSetLayout();
    struct PC {
        uint32_t numInputs;
        uint32_t numOutputs;
    } const                 pc              { layer1.numInputs, layer1.numOutputs };
    ZPipelineLayout			pipelineLayout  = lm.createPipelineLayout({ dsLayout }, ZPushRange<PC>(stage));
    ZPipeline				pipeline        = createComputePipeline(shader, pipelineLayout);

    // random initialization
    {
        std::vector<float> cpuInputs(layer1.numInputs, 0.0f);
        for(size_t i = 0; i < 10; ++i) {
            cpuInputs[i] = 1.0f;
        }
        lm.writeBinding(inputsBinding, cpuInputs);
        cpuInputs.clear();

        std::vector<float> cpuWeights1 = generateRandomWeights(layer1.numInputs, layer1.numOutputs);
        lm.writeBinding(weights1Binding, cpuWeights1);
        cpuWeights1.clear();

        std::vector<float> cpuBiases1(layer1.numOutputs, 0.01f); // mały, dodatni bias na start dla ReLU
        lm.writeBinding(biases1Binding, cpuBiases1);
        cpuBiases1.clear();

        std::vector<float> cpuWeights2 = generateRandomWeights(layer2.numInputs, layer2.numOutputs);
        lm.writeBinding(weights2Binding, cpuWeights2);
        cpuWeights2.clear();

        std::vector<float> cpuBiases2(layer2.numOutputs, 0.01f); // mały, dodatni bias na start dla ReLU
        lm.writeBinding(biases2Binding, cpuBiases2);
        cpuBiases2.clear();

        std::vector<float> cpuOutputs(layer1.numOutputs, 0.0f); // Tu wyląduje wynik
        lm.writeBinding(outputsBinding, cpuOutputs);
        cpuOutputs.clear();
    }

	{
        uint32_t localSizeX = 64;
        uint32_t groupCountX = (layer1.numOutputs + localSizeX - 1) / localSizeX;

		OneShotCommandBuffer cmd(ctx.device, ctx.computeQueue);
		commandBufferBindPipeline(cmd, pipeline);
        commandBufferPushConstants(cmd, pipelineLayout, pc);
        commandBufferDispatch(cmd, UVec3(groupCountX, 1, 1));
	}

    // Mapowanie pamięci z GPU (Vtf powinno mieć do tego prostą funkcję)
    std::vector<float> result;
    lm.readBinding(outputsBinding, result);

    std::cout << "=== WYNIKI PIERWSZEGO CHODU SIECI ===\n";
    for(size_t i = 0; i < result.size(); ++i) {
        std::cout << "Neuron [" << i << "]: " << result[i] << "\n";
    }

    return 0;
}

} // unnamed namespace

template<> struct TestRecorder<BACKPROP_OCR>
{
	static bool record(TestRecord&);
};
bool TestRecorder<BACKPROP_OCR>::record(TestRecord& record)
{
    record.name = "backprop_ocr";
	record.call = &prepareTest;
    record.visible = false;
	return true;
}
