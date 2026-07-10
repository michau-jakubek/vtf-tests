#version 460
#extension GL_EXT_descriptor_heap: require
#extension GL_EXT_nonuniform_qualifier: require
#extension GL_EXT_ray_tracing : require

layout(location = 0) rayPayloadInEXT uint hitValue;

void main()
{
    uint idx = gl_LaunchIDEXT.x;
    hitValue = idx + 511;
}

