<prompt>
  <task>Generate Python that posts this ComfyUI workflow JSON to the /prompt API.</task>
  <notes>
    <note>Uses cumulative inpainting. Each stage consumes the decoded image of the previous stage.</note>
    <note>VAEEncodeForInpaint + denoise=0.55 preserves base and adds only the masked piece.</note>
    <note>SaveImage at every stage outputs the FULL character (not only the patch).</note>
  </notes>

  <parameters>
    <ckpt>AnythingV5.safetensors</ckpt>
    <width>768</width>
    <height>768</height>
    <steps>26</steps>
    <cfg>6.5</cfg>
    <sampler>dpmpp_2m</sampler>
    <scheduler>karras</scheduler>
    <denoise>0.55</denoise>
    <base_image>./base_body.png</base_image>

    <!-- masks (L/grayscale) -->
    <mask_boots>./masks/boots.png</mask_boots>
    <mask_pants>./masks/pants.png</mask_pants>
    <mask_chest>./masks/chest.png</mask_chest>
    <mask_gloves>./masks/gloves.png</mask_gloves>
    <mask_helmet>./masks/helmet.png</mask_helmet>
    <mask_weapon>./masks/weapon.png</mask_weapon>
  </parameters>

  <prompts>
    <positive_common>
      2D chibi RPG fantasy, mobile game asset, colorful cartoon, clean smooth outlines, soft shading,
      single character, full body, front view, {{GENDER}} {{CLASS}}, neutral idle pose, consistent proportions.
    </positive_common>
    <negative_common>
      worst quality, low quality, text, watermark, logo, 3d, realistic, photorealistic, collage, spritesheet
    </negative_common>

    <!-- Material (edite estes dois para Leather/Iron/…/Mithril) -->
    <material_name>{{MATERIAL_NAME}}</material_name>
    <material_desc>{{MATERIAL_DESC}}</material_desc>

    <stage_pos_boots>
      {{positive_common}}; wearing {{material_name}} boots ({{material_desc}}).
    </stage_pos_boots>
    <stage_neg_boots>
      {{negative_common}}, no pants, no chest armor/robe, no gloves, no helmet, no weapon
    </stage_neg_boots>

    <stage_pos_pants>
      {{positive_common}}; wearing {{material_name}} boots and {{material_name}} pants/greaves ({{material_desc}}).
    </stage_pos_pants>
    <stage_neg_pants>
      {{negative_common}}, no chest armor/robe, no gloves, no helmet, no weapon
    </stage_neg_pants>

    <stage_pos_chest>
      {{positive_common}}; wearing {{material_name}} boots, pants and
      {{material_name}} {{chest_word}} ({{material_desc}}).
    </stage_pos_chest>
    <stage_neg_chest>
      {{negative_common}}, no gloves, no helmet, no weapon
    </stage_neg_chest>

    <stage_pos_gloves>
      {{positive_common}}; wearing full set with {{material_name}} gloves/gauntlets ({{material_desc}}).
    </stage_pos_gloves>
    <stage_neg_gloves>
      {{negative_common}}, no helmet, no weapon
    </stage_neg_gloves>

    <stage_pos_helmet>
      {{positive_common}}; full set with {{material_name}} {{helmet_word}} ({{material_desc}}).
    </stage_pos_helmet>
    <stage_neg_helmet>
      {{negative_common}}, no weapon
    </stage_neg_helmet>

    <stage_pos_weapon>
      {{positive_common}}; full set with {{material_name}} {{weapon_word}} ({{material_desc}}).
    </stage_pos_weapon>
    <stage_neg_weapon>
      {{negative_common}}
    </stage_neg_weapon>
  </prompts>

  <!-- WORKFLOW JSON (for 1 material). Cursor should fill the {{...}} and post to /prompt -->
  <workflow-json><![CDATA[
{
  "prompt": {
    "ckpt": {"class_type":"CheckpointLoaderSimple","inputs":{"ckpt_name":"AnythingV5.safetensors"}},

    "pos_boots": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_pos_boots}}","clip":["ckpt",1]}},
    "neg_boots": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_neg_boots}}","clip":["ckpt",1]}},

    "pos_pants": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_pos_pants}}","clip":["ckpt",1]}},
    "neg_pants": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_neg_pants}}","clip":["ckpt",1]}},

    "pos_chest": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_pos_chest}}","clip":["ckpt",1]}},
    "neg_chest": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_neg_chest}}","clip":["ckpt",1]}},

    "pos_gloves": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_pos_gloves}}","clip":["ckpt",1]}},
    "neg_gloves": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_neg_gloves}}","clip":["ckpt",1]}},

    "pos_helmet": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_pos_helmet}}","clip":["ckpt",1]}},
    "neg_helmet": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_neg_helmet}}","clip":["ckpt",1]}},

    "pos_weapon": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_pos_weapon}}","clip":["ckpt",1]}},
    "neg_weapon": {"class_type":"CLIPTextEncode","inputs":{"text":"{{stage_neg_weapon}}","clip":["ckpt",1]}},

    "base_img": {"class_type":"LoadImage","inputs":{"image":"./base_body.png"}},

    "m_boots": {"class_type":"LoadImage","inputs":{"image":"./masks/boots.png"}},
    "m_pants": {"class_type":"LoadImage","inputs":{"image":"./masks/pants.png"}},
    "m_chest": {"class_type":"LoadImage","inputs":{"image":"./masks/chest.png"}},
    "m_gloves": {"class_type":"LoadImage","inputs":{"image":"./masks/gloves.png"}},
    "m_helmet": {"class_type":"LoadImage","inputs":{"image":"./masks/helmet.png"}},
    "m_weapon": {"class_type":"LoadImage","inputs":{"image":"./masks/weapon.png"}},

    /* BOOTS */
    "enc_boots": {"class_type":"VAEEncodeForInpaint","inputs":{"pixels":["base_img",0],"mask":["m_boots",0],"vae":["ckpt",2],"grow_mask_by":4}},
    "ks_boots": {"class_type":"KSampler","inputs":{"seed":{{SEED_BOOTS}},"steps":26,"cfg":6.5,"sampler_name":"dpmpp_2m","scheduler":"karras","denoise":0.55,"model":["ckpt",0],"positive":["pos_boots",0],"negative":["neg_boots",0],"latent_image":["enc_boots",0]}},
    "dec_boots": {"class_type":"VAEDecode","inputs":{"samples":["ks_boots",0],"vae":["ckpt",2]}},
    "save_boots": {"class_type":"SaveImage","inputs":{"images":["dec_boots",0],"filename_prefix":"stage_boots"}},

    /* PANTS (uses BOOTS decoded image as input) */
    "enc_pants": {"class_type":"VAEEncodeForInpaint","inputs":{"pixels":["dec_boots",0],"mask":["m_pants",0],"vae":["ckpt",2],"grow_mask_by":4}},
    "ks_pants": {"class_type":"KSampler","inputs":{"seed":{{SEED_PANTS}},"steps":26,"cfg":6.5,"sampler_name":"dpmpp_2m","scheduler":"karras","denoise":0.55,"model":["ckpt",0],"positive":["pos_pants",0],"negative":["neg_pants",0],"latent_image":["enc_pants",0]}},
    "dec_pants": {"class_type":"VAEDecode","inputs":{"samples":["ks_pants",0],"vae":["ckpt",2]}},
    "save_pants": {"class_type":"SaveImage","inputs":{"images":["dec_pants",0],"filename_prefix":"stage_pants"}},

    /* CHEST */
    "enc_chest": {"class_type":"VAEEncodeForInpaint","inputs":{"pixels":["dec_pants",0],"mask":["m_chest",0],"vae":["ckpt",2],"grow_mask_by":4}},
    "ks_chest": {"class_type":"KSampler","inputs":{"seed":{{SEED_CHEST}},"steps":26,"cfg":6.5,"sampler_name":"dpmpp_2m","scheduler":"karras","denoise":0.55,"model":["ckpt",0],"positive":["pos_chest",0],"negative":["neg_chest",0],"latent_image":["enc_chest",0]}},
    "dec_chest": {"class_type":"VAEDecode","inputs":{"samples":["ks_chest",0],"vae":["ckpt",2]}},
    "save_chest": {"class_type":"SaveImage","inputs":{"images":["dec_chest",0],"filename_prefix":"stage_chest"}},

    /* GLOVES */
    "enc_gloves": {"class_type":"VAEEncodeForInpaint","inputs":{"pixels":["dec_chest",0],"mask":["m_gloves",0],"vae":["ckpt",2],"grow_mask_by":2}},
    "ks_gloves": {"class_type":"KSampler","inputs":{"seed":{{SEED_GLOVES}},"steps":26,"cfg":6.5,"sampler_name":"dpmpp_2m","scheduler":"karras","denoise":0.55,"model":["ckpt",0],"positive":["pos_gloves",0],"negative":["neg_gloves",0],"latent_image":["enc_gloves",0]}},
    "dec_gloves": {"class_type":"VAEDecode","inputs":{"samples":["ks_gloves",0],"vae":["ckpt",2]}},
    "save_gloves": {"class_type":"SaveImage","inputs":{"images":["dec_gloves",0],"filename_prefix":"stage_gloves"}},

    /* HELMET */
    "enc_helmet": {"class_type":"VAEEncodeForInpaint","inputs":{"pixels":["dec_gloves",0],"mask":["m_helmet",0],"vae":["ckpt",2],"grow_mask_by":2}},
    "ks_helmet": {"class_type":"KSampler","inputs":{"seed":{{SEED_HELMET}},"steps":26,"cfg":6.5,"sampler_name":"dpmpp_2m","scheduler":"karras","denoise":0.55,"model":["ckpt",0],"positive":["pos_helmet",0],"negative":["neg_helmet",0],"latent_image":["enc_helmet",0]}},
    "dec_helmet": {"class_type":"VAEDecode","inputs":{"samples":["ks_helmet",0],"vae":["ckpt",2]}},
    "save_helmet": {"class_type":"SaveImage","inputs":{"images":["dec_helmet",0],"filename_prefix":"stage_helmet"}},

    /* WEAPON */
    "enc_weapon": {"class_type":"VAEEncodeForInpaint","inputs":{"pixels":["dec_helmet",0],"mask":["m_weapon",0],"vae":["ckpt",2],"grow_mask_by":2}},
    "ks_weapon": {"class_type":"KSampler","inputs":{"seed":{{SEED_WEAPON}},"steps":26,"cfg":6.5,"sampler_name":"dpmpp_2m","scheduler":"karras","denoise":0.55,"model":["ckpt",0],"positive":["pos_weapon",0],"negative":["neg_weapon",0],"latent_image":["enc_weapon",0]}},
    "dec_weapon": {"class_type":"VAEDecode","inputs":{"samples":["ks_weapon",0],"vae":["ckpt",2]}},
    "save_weapon": {"class_type":"SaveImage","inputs":{"images":["dec_weapon",0],"filename_prefix":"stage_weapon"}}
  },
  "client_id": "chibi-evolution"
}
  ]]></workflow-json>

  <rules>
    <rule>For Mage use <chest_word>robe</chest_word> and <helmet_word>wizard hat</helmet_word>.</rule>
    <rule>For Warrior/Archer use <chest_word>body armor</chest_word> and <helmet_word>helmet</helmet_word>.</rule>
    <rule>Set <weapon_word> to sword (Warrior), staff (Mage), bow (Archer).</rule>
    <rule>Duplicate this block per material tier (Leather → Mithril) and update the stage prompts with {{MATERIAL_NAME}}/{{MATERIAL_DESC}}.</rule>
    <rule>Seeds should be deterministic per (class, gender, stage, material) to stabilize outputs.</rule>
  </rules>
</prompt>
