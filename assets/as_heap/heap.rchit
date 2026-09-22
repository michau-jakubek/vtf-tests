#version 460
#extension GL_EXT_descriptor_heap: require
#extension GL_EXT_nonuniform_qualifier: require
#extension GL_EXT_ray_tracing : require

layout(constant_id = 0) const uint LANES = 32;

layout(location = 0) rayPayloadInEXT uint hitValue;

layout(descriptor_heap) buffer Tlas1_Data { uint data[]; } tlas1_data[];
layout(push_constant) uniform Bindings {
    uint tlas1;
	uint tlas1_dataIn;
	uint tlas1_dataOut;
} bindings;

void main()
{
    uint idx = gl_LaunchIDEXT.x;
    hitValue = tlas1_data[bindings.tlas1_dataIn].data[idx];
}

