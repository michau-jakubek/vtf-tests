#version 450

#extension GL_EXT_nonuniform_qualifier : require

layout(binding = TEXTURE_VIEWS) uniform texture2D textures[];
layout(binding = ONLY_SAMPLER) uniform sampler sam;
layout(push_constant) uniform FramebufferSize { ivec2 size; };
layout(location = 0) flat in int inst;
layout(location = 0) out vec4 color;

const vec4 colors[] = { vec4(1,0,0,1), vec4(0,1,0,1), vec4(0,0,1,0),
                        vec4(1,1,0,1), vec4(0,1,1,1), vec4(1,0,1,1),
						vec4(1,1,0.5,1), vec4(0.5,1,1,1), vec4(1,0.5,1,1) };

void main()
{
	vec2 coord = gl_FragCoord.xy / size;
	vec4 texel = texture(sampler2D(textures[nonuniformEXT(inst)], sam), coord);
	if (texel.x == 0)
		color = vec4(0);
	else
		color = colors[int(1.0 / texel.x) % colors.length()];
}

