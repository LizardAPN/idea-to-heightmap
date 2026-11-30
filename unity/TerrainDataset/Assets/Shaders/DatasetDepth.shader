Shader "Hidden/HeightmapDataset/Depth"
{
    Properties { _ClassId ("Semantic class", Float) = 1 }
    SubShader
    {
        Tags { "RenderType"="Opaque" "TerrainCompatible"="True" }
        Pass
        {
            ZWrite On
            Cull Back
            CGPROGRAM
            #pragma target 3.0
            #pragma vertex vert
            #pragma fragment frag
            #include "UnityCG.cginc"
            struct appdata { float4 vertex : POSITION; };
            struct v2f { float4 pos : SV_POSITION; float depth : TEXCOORD0; };
            float _ClassId;
            v2f vert(appdata v)
            {
                v2f o;
                o.pos = UnityObjectToClipPos(v.vertex);
                o.depth = -UnityObjectToViewPos(v.vertex).z;
                return o;
            }
            float4 frag(v2f i) : SV_Target { return float4(i.depth, _ClassId, 0, 1); }
            ENDCG
        }
    }
    Fallback Off
}
