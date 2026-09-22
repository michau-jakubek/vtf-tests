#version 460
#extension GL_EXT_descriptor_heap: require
#extension GL_EXT_nonuniform_qualifier: require
#extension GL_EXT_ray_tracing : require

layout(constant_id = 0) const uint LANES = 32;

layout(location = 0) rayPayloadInEXT uint hitValue;

layout(binding = 1) buffer Tlas1_Data { uint data[LANES]; } tlas1_dataIn;

void main()
{
    uint idx = gl_LaunchIDEXT.x;
    hitValue = tlas1_dataIn.data[idx];
}

