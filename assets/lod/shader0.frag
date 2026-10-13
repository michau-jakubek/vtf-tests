#version 450

#extension GL_EXT_nonuniform_qualifier : require
//#extension GL_EXT_terminate_invocation : require

layout(binding = SAMPLED_VIEW) uniform sampler2D combined;
layout(binding = IMAGE_VIEWS, rgba32f) uniform image2D images[];
layout(binding = RAPORT) buffer Raport { uint data[]; } raport;

layout(location = 0) flat in int inst;
layout(location = 0) out vec4 color;

void main()
{
	ivec2 size = imageSize(images[nonuniformEXT(inst)]);
	vec2 coord = gl_FragCoord.xy / size;
	vec4 texel = texture(combined, coord);
	color = texel;

	if (gl_FragCoord.x <= 1.0 && gl_FragCoord.y <= 1.0 )
	{
		for (uint k = 0; k < raport.data[100]; ++k) {
			raport.data[k] = imageSize(images[nonuniformEXT(k)]).x;
		}
		raport.data[0] = uint(size.x);
	}
}

