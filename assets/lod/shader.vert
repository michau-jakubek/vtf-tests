#version 450

layout(location = 0) in vec4 pos;
layout(location = 0) out uint inst;

void main()
{
    gl_Position = pos;
	inst = gl_InstanceIndex;
}

