import { useEffect, useState } from 'react'
import { Card, List, Typography } from 'antd'
import { useParams } from 'react-router-dom'
import Plot from 'react-plotly.js'
import { api } from '../api'

export default function JourneyDetail() {
  const { sessionId } = useParams()
  const [journey, setJourney] = useState<any | null>(null)
  const [figure, setFigure] = useState<any | null>(null)

  useEffect(() => {
    if (!sessionId) return
    api.get(`/journey/${sessionId}`).then((res) => setJourney(res.data)).catch(() => undefined)
    api.get(`/journey/${sessionId}/plot`).then((res) => setFigure(JSON.parse(res.data.figure_json))).catch(() => undefined)
  }, [sessionId])

  return (
    <div>
      <Typography.Title level={3}>Journey Detail</Typography.Title>
      <Card style={{ marginBottom: 16 }}>
        {figure && <Plot data={figure.data} layout={figure.layout} style={{ width: '100%' }} />}
      </Card>
      <Card title="痛点列表">
        <List
          dataSource={journey?.pain_points || []}
          renderItem={(item: any) => (
            <List.Item>
              <List.Item.Meta
                title={`事件 #${item.event_index} | ${item.node_id}`}
                description={`${item.trigger_rules.join(', ')} | ${journey?.llm_reports?.[`${item.session_id}_${item.event_index}`] || '暂无归因'}`}
              />
            </List.Item>
          )}
        />
      </Card>
    </div>
  )
}
