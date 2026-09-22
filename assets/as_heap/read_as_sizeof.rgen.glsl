
#version 460
#extension GL_EXT_descriptor_heap: require
#extension GL_EXT_nonuniform_qualifier: require
#extension GL_EXT_ray_tracing : require

layout(constant_id = 0) const uint LANES = 32;

layout(binding = 0) buffer SummaryBuffer { uint data[LANES]; } summaryBuffer;

uint readAsSizeof()
{
	return 123;
}

void main()
{
	summaryBuffer.data[0] = LANES;
	summaryBuffer.data[1] = readAsSizeof();
}

