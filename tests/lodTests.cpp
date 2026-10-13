#include "lodTests.hpp"
#include "vtfBacktrace.hpp"
#include "vtfCommandLine.hpp"
#include "vtfProgramCollection.hpp"
#include "vtfCanvas.hpp"
#include "vtfGlfwEvents.hpp"
#include "vtfDSBMgr.hpp"
#include "vtfZCommandBuffer.hpp"
#include "vtfZRenderPass.hpp"
#include "vtfZRenderPass2.hpp"
#include "vtfIotaUtils.hpp"

namespace
{
using namespace vtf;

struct Params
{
	add_cref<std::string> assets;
	Params(add_cref<std::string> assets_)
		: assets(assets_) {	}
};

TriLogicInt runTests (add_ref<Canvas> canvas, add_cref<Params> params);
TriLogicInt prepareTests (add_cref<TestRecord> record, add_ref<CommandLine> cmdLine)
{
	MULTI_UNREF(record, cmdLine);
	Params params(record.assets);

    add_cref<GlobalAppFlags> gf = getGlobalAppFlags();
	CanvasStyle canvasStyle = Canvas::DefaultStyle;

	auto onEnablingFeatures = [&](add_ref<DeviceCaps> caps)
	{
		const auto synchronization2 = &VkPhysicalDeviceVulkan13Features::synchronization2;
		caps.addUpdateFeatureIf(synchronization2).checkSupported("synchronization2");
		caps.addExtension(VK_KHR_SYNCHRONIZATION_2_EXTENSION_NAME).checkSupported();

		const auto runtimeDescriptorArray = &VkPhysicalDeviceVulkan12Features::runtimeDescriptorArray;
		caps.addUpdateFeatureIf(runtimeDescriptorArray).checkSupported("runtimeDescriptorArray");

		const auto shaderStorageImageArrayNonUniformIndexing =
			&VkPhysicalDeviceVulkan12Features::shaderStorageImageArrayNonUniformIndexing;
		caps.addUpdateFeatureIf(shaderStorageImageArrayNonUniformIndexing)
			.checkSupported("shaderStorageImageArrayNonUniformIndexing");

		const auto shaderSampledImageArrayNonUniformIndexing =
			&VkPhysicalDeviceVulkan12Features::shaderSampledImageArrayNonUniformIndexing;
		caps.addUpdateFeatureIf(shaderSampledImageArrayNonUniformIndexing)
			.checkSupported("shaderSampledImageArrayNonUniformIndexing");

		const auto descriptorIndexing = &VkPhysicalDeviceVulkan12Features::descriptorIndexing;
		caps.addUpdateFeatureIf(descriptorIndexing).checkSupported("descriptorIndexing");
		caps.addExtension(VK_EXT_DESCRIPTOR_INDEXING_EXTENSION_NAME).checkSupported();
	};

	canvasStyle.surfaceFormatFlags |= (VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT);
	Canvas cs(record.name, gf.layers, strings(), strings(), canvasStyle, onEnablingFeatures, Version(1, 3));

	std::cout << std::endl;
	printPhysicalDevice(cs.device, std::cout);
	std::cout << std::endl;

	return runTests(cs, params);
}

void generateCheckerBoard (
	add_ref<VertexInput> vi,
	uint32_t sizeX, uint32_t sizeY, bool cw,
	float z = 0.0f, bool board = false)
{
	const float dx  = 2.0f / float(sizeX);
	const float dy  = 2.0f / float(sizeY);

	std::vector<Vec4> ts;

	for (uint32_t y = 0; y < sizeY; ++y)
	{
		for (uint32_t x = 0; x < sizeX; ++x)
		{
			if (board && (((x + y) & 1) == 0))
				continue;

			float left   = float(x) * dx - 1.0f;
			float right  = left + dx;

			float top    = float(y) * dy - 1.0f;
			float bottom = top + dy;

			if (cw)
			{
				ts.emplace_back(left, bottom, z, 1);
				ts.emplace_back(left, top, z, 1);
				ts.emplace_back(right, top, z, 1);

				ts.emplace_back(right, top, z, 1);
				ts.emplace_back(right, bottom, z, 1);
				ts.emplace_back(left, bottom, z, 1);
			}
			else
			{
				ts.emplace_back(left, bottom, z, 1);
				ts.emplace_back(right, bottom, z, 1);
				ts.emplace_back(right, top, z, 1);

				ts.emplace_back(right, top, z, 1);
				ts.emplace_back(left, top, z, 1);
				ts.emplace_back(left, bottom, z, 1);
			}
		}
	}

	//ts = VertexInput::fullQuadList<Vec4>();
	vi.binding(0).addAttributes(ts);
}

TriLogicInt runTests (add_ref<Canvas> canvas, add_cref<Params> params)
{
	add_cref<ZDeviceInterface>	di(canvas.device.getInterface()); UNREF(di);
	ZCommandPool				cmdPool = createCommandPool(canvas.device, canvas.graphicsQueue);
	LayoutManager				lm(canvas.device, cmdPool);

	VertexInput					vertexInput(canvas.device);

	struct Bindings
	{
		uint32_t sampledView = INVALID_UINT32;
		uint32_t imageViews = INVALID_UINT32;
		uint32_t textureViews = INVALID_UINT32;
		uint32_t sampler = INVALID_UINT32;
		uint32_t raport = INVALID_UINT32;
		void preamble(add_ref<std::ostream> str) const {
			str << " -DSAMPLED_VIEW=" << sampledView;
			str << " -DIMAGE_VIEWS=" << imageViews;
			str << " -DTEXTURE_VIEWS=" << textureViews;
			str << " -DONLY_SAMPLER=" << sampler;
			str << " -DRAPORT=" << raport;
		}
	} bindings;

	ZImageUsageFlags imageUsage(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT,
								VK_IMAGE_USAGE_SAMPLED_BIT,
								VK_IMAGE_USAGE_STORAGE_BIT);
	const uint32_t smallestLevelSize = 8;
	const uint32_t maxLevels = 4;
	const uint32_t baseSize = smallestLevelSize * (1u << (maxLevels - 1));

	const VkFrontFace frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	generateCheckerBoard(vertexInput, 10, 15, (frontFace == VK_FRONT_FACE_CLOCKWISE), 0.0f, false);

	// maybe literals  :)
	// Create an image (sampled image) with %levels% of mip levels:
	ZImage sampledImage = createImage(canvas.device, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_TYPE_2D,
		baseSize, baseSize,
										imageUsage, VK_SAMPLE_COUNT_1_BIT, maxLevels);
	ZImageView sampledView = createImageView(sampledImage, VK_FORMAT_UNDEFINED,
		VK_IMAGE_VIEW_TYPE_MAX_ENUM, VK_IMAGE_ASPECT_FLAG_BITS_MAX_ENUM);
	ZSampler sampler = createSampler(sampledView, true, true, true);

	// Create another image with the same mip levels:
	ZImage image = createImage(canvas.device, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_TYPE_2D,
		baseSize, baseSize,
								imageUsage, VK_SAMPLE_COUNT_1_BIT, maxLevels);
	std::vector<ZImageView> levelViews(maxLevels);
	for (uint32_t lv = 0; lv < maxLevels; ++lv)
	{
		levelViews[lv] = createImageView(image, VK_FORMAT_UNDEFINED,
			VK_IMAGE_VIEW_TYPE_MAX_ENUM, VK_IMAGE_ASPECT_FLAG_BITS_MAX_ENUM, lv, 1);
	}

	ZBuffer raport = createBuffer<uint32_t>(canvas.device, 256, ZBufferUsageStorageUniform);

	bindings.imageViews = lm.addArrayBinding(levelViews, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_IMAGE_LAYOUT_GENERAL);
	bindings.textureViews = lm.addArrayBinding(levelViews, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, VK_IMAGE_LAYOUT_GENERAL);
	bindings.sampler = lm.addBinding(sampler);
	bindings.sampledView = lm.addBinding(sampledView, sampler);
	bindings.raport = lm.addBinding(raport, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER);

	const VkClearValue			clearColor{ { { 0.5f, 0.5f, 0.5f, 0.5f } } };
	const std::vector<RPA>		colors {
		RPA(AttachmentDesc::Color, VK_FORMAT_R32G32B32A32_SFLOAT, clearColor,
									VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_ATTACHMENT_OPTIMAL),
								};
	const ZAttachmentPool		attachmentPool(colors);
	//const ZSubpassDependency2	dep;
	const ZSubpassDescription2	subpass0({ RPAR(0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) });
	//const ZSubpassDescription2	subpass1({ RPAR(0u, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) });
	ZRenderPass					renderpass = createRenderPass(canvas.device, attachmentPool, subpass0);

	std::vector<ZFramebuffer> framebuffers(maxLevels);
	for (uint32_t mip = 0; mip < maxLevels; ++mip)
	{
		uint32_t size = (((1u << (maxLevels - 1)) >> mip) * smallestLevelSize);
		framebuffers[mip] = createFramebuffer(renderpass, makeExtent2D(size, size), span::make_span(levelViews, mip, 1));
	}

	std::ostringstream preamble;
	bindings.preamble(preamble);
	ProgramCollection			programs(canvas.device, params.assets);
	programs.addFromFile(VK_SHADER_STAGE_VERTEX_BIT, "shader.vert");
	programs.addFromFile(VK_SHADER_STAGE_FRAGMENT_BIT, "present.frag", {}, preamble.str());
	programs.addFromFile(VK_SHADER_STAGE_FRAGMENT_BIT, "shader0.frag", {}, preamble.str());
	const GlobalAppFlags		flags(getGlobalAppFlags());
	programs.buildAndVerify(Version(1, 3), Version(1, 4), flags.spirvValidate, false, true);

	ZShaderModule				vertModule = programs.getShader(VK_SHADER_STAGE_VERTEX_BIT);
	ZShaderModule				presentFragModule = programs.getShader(VK_SHADER_STAGE_FRAGMENT_BIT, 0);
	ZShaderModule				frag0Module = programs.getShader(VK_SHADER_STAGE_FRAGMENT_BIT, 1);

	struct FramebufferSize
	{
		uint32_t width, height;
	};
	ZPushRange<FramebufferSize> pushRange{};
	ZDescriptorSetLayout		dsLayout = lm.createDescriptorSetLayout();
	ZPipelineLayout				pipelineLayout = lm.createPipelineLayout({ dsLayout }, pushRange);
	ZRenderPass					presentRenderpass = createSinglePresentationRenderPass(
														canvas.device, canvas.surfaceFormat, clearColor);
	ZPipeline					presentPipeline = createGraphicsPipeline(pipelineLayout, presentRenderpass,
														vertexInput, vertModule, presentFragModule, frontFace,
														VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR);
	std::vector<ZPipeline>		pipelines(maxLevels);
	for (uint32_t mip = 0; mip < maxLevels; ++mip)
	{
		pipelines[mip] = createGraphicsPipeline(pipelineLayout, renderpass,
			vertexInput, vertModule, frag0Module, frontFace,
			framebufferGetSize(framebuffers[mip]));
	}

	{
		{
			LayoutManager::BindingRW rw{};
			rw.dstElementIndex = 100;
			lm.writeBinding(bindings.raport, maxLevels, rw);
		}

		for (uint32_t k = 0; k < maxLevels; ++k)
		{
			{
				auto levelByteSize = imageCalcMipLevelsSize(sampledImage, k, 1);
				size_t levelTexelCount = size_t(levelByteSize) / sizeof(Vec4);
				std::vector<Vec4> data(levelTexelCount + 13, Vec4(1.0f / float(k + 1)));
				std::fill_n(data.begin(), 13, Vec4(13));
				LayoutManager::BindingRW rwSampledLevel{};
				rwSampledLevel.srcElementIndex = 13;
				rwSampledLevel.viewLevel = k;
				lm.writeBinding(bindings.sampledView, data, rwSampledLevel);
			}

			bool okView = false; UNREF(okView);
			{
				std::vector<Vec4> data;
				LayoutManager::BindingRW rwSampledLevel{};
				rwSampledLevel.viewLevel = k;
				rwSampledLevel.dstElementIndex = 13;
				lm.readBinding(bindings.sampledView, data, rwSampledLevel);
				auto levelByteSize = imageCalcMipLevelsSize(sampledImage, k, 1);
				size_t levelTexelCount = size_t(levelByteSize) / sizeof(Vec4);
				if (levelTexelCount + 13 == data.size())
				{
					std::fill_n(data.begin(), 13, Vec4(133));
					std::vector<Vec4> refData(data.size(), Vec4(1.0f / float(k + 1)));
					std::fill_n(refData.begin(), 13, Vec4(133));
					okView = refData == data;
				}
			}
		}
	}

    std::cout << "Press Ctrl+R to switch between consecutive levels...\n";

	int drawTrigger = 1;
	canvas.events().setDefault(drawTrigger);

	/*
	*  Minification get started when sampling image is bigger than render area.
	*  For example, if image 1024x1024 is sampled into 16x16 area thus one pixel
	*  will contains 1024/16=64 texels and 5 mip level should be activated.
	*/
	const uint32_t levelsToTest = std::min(100u, maxLevels);
	uint32_t currentLevel = 0;
	ZBuffer staggingBuffers[2];
	std::vector<Vec4> sampledData, levelData;
	LayoutManager::StaggingBindingRW rwSampled{};
		rwSampled.staggingBuffers = staggingBuffers;
		rwSampled.bufferIndex = 0;
	LayoutManager::StaggingBindingRW rwLevel{};
		rwLevel.staggingBuffers = staggingBuffers;
		rwLevel.bufferIndex = 1;

	auto onCommandRecording = [&](add_ref<Canvas>, add_cref<Canvas::Swapchain> swapchain,
									ZCommandBuffer cmd, ZFramebuffer presentFramebuffer)
	{
		sampledData.clear();
		levelData.clear();

		const uint32_t actualLevel = currentLevel % levelsToTest;

		uint32_t vertexBinding = 0;
		uint32_t instanceCount = 1;
		uint32_t firstVertex = 0;
		uint32_t firstInstance = actualLevel;

		{
			auto levelByteSize = imageCalcMipLevelsSize(sampledImage, actualLevel, 1);
			size_t levelTexelCount = size_t(levelByteSize) / sizeof(Vec4);
			std::vector<Vec4> data(levelTexelCount + 13, Vec4(13));
			LayoutManager::BindingRW rwClaerLevel{};
			rwClaerLevel.descriptorArrayElement = actualLevel;
			lm.writeBinding(bindings.imageViews, data, rwClaerLevel);
		}

		commandBufferBegin(cmd);
		commandBufferBindVertexBuffers(cmd, vertexInput);

		{
			auto rpbi = commandBufferBeginRenderPass(cmd, framebuffers[actualLevel]);
			commandBufferBindPipeline(cmd, pipelines[actualLevel]);
			commandBufferDraw(cmd, vertexInput, vertexBinding, instanceCount, firstVertex, firstInstance);
			commandBufferEndRenderPass(rpbi);
		}

		rwSampled.viewLevel = actualLevel;
		rwSampled.commandBuffer = *cmd;
		lm.readBinding(bindings.sampledView, sampledData, rwSampled);

		rwLevel.descriptorArrayElement = actualLevel;
		rwLevel.commandBuffer = *cmd;
		lm.readBinding(bindings.imageViews, levelData, rwLevel);

		{
			commandBufferSetViewportAndScissor(cmd, swapchain);
			auto rpbi = commandBufferBeginRenderPass(cmd, presentFramebuffer);
			commandBufferBindPipeline(cmd, presentPipeline);
			commandBufferPushConstants(cmd, pipelineLayout,
				FramebufferSize{ swapchain.extent.width, swapchain.extent.height });
			commandBufferDraw(cmd, vertexInput, vertexBinding, instanceCount, firstVertex, firstInstance);
			commandBufferEndRenderPass(rpbi);
		}

		commandBufferEnd(cmd);
	};

	auto onAfterRecording = [&](add_ref<Canvas>)
	{
		const bool matches = sampledData == levelData;

		std::cout << "Processed level " << (currentLevel % levelsToTest) << std::endl;
		const VkExtent2D fbSize = framebufferGetSize(framebuffers[currentLevel % levelsToTest]);
		std::cout << "Framebuffer " << fbSize.width << 'x' << fbSize.width
			<< ", matches: " << boolean(matches, true) << std::endl;

		const uint32_t sampledBufferCount = bufferGetElementCount<Vec4>(staggingBuffers[0]);
		const uint32_t levelBufferCount = bufferGetElementCount<Vec4>(staggingBuffers[1]);
		std::cout << "Sampled count: " << sampledBufferCount << ", level count: " << levelBufferCount << std::endl;

		std::vector<uint32_t> raportData;
		lm.readBinding(bindings.raport, raportData);
		std::cout << "Raport: ";
		for (uint32_t id = 0; id < maxLevels; ++id)
			std::cout << raportData[id] << ' ';
		std::cout << std::endl;

		currentLevel = currentLevel + 1;
	};

	return canvas.run(onCommandRecording, presentRenderpass, std::ref(drawTrigger),
						{/*onIdle*/ }, onAfterRecording, cmdPool);
}

} // unnamed namespace

template<> struct TestRecorder<LOD>
{
	static bool record (TestRecord&);
};
bool TestRecorder<LOD>::record (TestRecord& record)
{
	record.name = "lod";
	record.call = &prepareTests;
	return true;
}
