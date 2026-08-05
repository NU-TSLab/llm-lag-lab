BEGIN;

TRUNCATE hierarchy_nodes RESTART IDENTITY;

INSERT INTO hierarchy_nodes (
    metadata_id, level, type, content, embedding, source_text,
    source_location, metadata, source_document_id
)
SELECT
    d.metadata_id,
    CASE
      WHEN coalesce(d.section, '') ~* '(abstract|summary|introduction|conclusion|overview|概要|要旨|はじめに|緒言|結論|まとめ|目的)' THEN 0
      WHEN coalesce(d.section, '') ~* '(background|related|comparison|system|evaluation|discussion|背景|関連|比較|システム|評価|考察)' THEN 1
      WHEN coalesce(d.section, '') ~* '(algorithm|equation|parameter|implementation|experimental|materials|fabrication|results|アルゴリズム|数式|パラメータ|実装|実験|材料|作製|結果)' THEN 2
      ELSE greatest(0, least(2, coalesce(d.level, 3) - 1))
    END AS level,
    CASE
      WHEN coalesce(d.section, '') ~* '(purpose|objective|aim|目的)' THEN '目的'
      WHEN coalesce(d.section, '') ~* '(background|introduction|背景|緒言|はじめに)' THEN '背景'
      WHEN coalesce(d.section, '') ~* '(method|procedure|system|fabrication|手法|方法|システム|作製)' THEN '手法'
      WHEN coalesce(d.section, '') ~* '(evaluation|measurement|評価|測定)' THEN '評価'
      WHEN coalesce(d.section, '') ~* '(result|performance|結果|性能)' THEN '結果'
      WHEN coalesce(d.section, '') ~* '(discussion|考察)' THEN '考察'
      WHEN coalesce(d.section, '') ~* '(limitation|future|課題|今後)' THEN '課題'
      WHEN coalesce(d.section, '') ~* '(conclusion|summary|結論|まとめ|概要|要旨|abstract)' THEN '概要'
      WHEN coalesce(d.section, '') ~* '(reference|参考文献)' THEN '参考文献'
      ELSE '本文'
    END AS type,
    d.content,
    d.embedding,
    d.content,
    concat_ws(', ', 'PDF=' || m.pdf_name, CASE WHEN d.page IS NOT NULL THEN 'page=' || d.page END,
              CASE WHEN nullif(d.section, '') IS NOT NULL THEN 'section=' || d.section END),
    jsonb_build_object(
      'source_document_id', d.id,
      'source_pdf', m.pdf_name,
      'original_level', d.level,
      'content_hash', d.content_hash,
      'embedding_reused', true,
      'classification_method', 'extractive_rule_v1'
    ),
    d.id
FROM documents d
JOIN metadata m ON m.id = d.metadata_id
WHERE d.embedding IS NOT NULL
ORDER BY d.metadata_id, coalesce(d.page, 0), d.id;

-- L1 nodes point to the first L0 node of the same paper.
WITH roots AS (
  SELECT metadata_id, min(node_id) FILTER (WHERE level = 0) AS l0_id,
         min(node_id) AS fallback_id
  FROM hierarchy_nodes GROUP BY metadata_id
)
UPDATE hierarchy_nodes n
SET parent_id = coalesce(r.l0_id, r.fallback_id)
FROM roots r
WHERE n.metadata_id = r.metadata_id AND n.level = 1
  AND n.node_id <> coalesce(r.l0_id, r.fallback_id);

-- L2 nodes point to the closest preceding L1 node, falling back to the L0 root.
WITH parents AS (
  SELECT child.node_id,
         coalesce(
           (SELECT p.node_id FROM hierarchy_nodes p
            WHERE p.metadata_id = child.metadata_id AND p.level = 1
              AND p.node_id < child.node_id ORDER BY p.node_id DESC LIMIT 1),
           (SELECT p.node_id FROM hierarchy_nodes p
            WHERE p.metadata_id = child.metadata_id AND p.level = 0
            ORDER BY p.node_id LIMIT 1)
         ) AS parent_id
  FROM hierarchy_nodes child WHERE child.level = 2
)
UPDATE hierarchy_nodes n SET parent_id = p.parent_id
FROM parents p WHERE n.node_id = p.node_id;

COMMIT;
