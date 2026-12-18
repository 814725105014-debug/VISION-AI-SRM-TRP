-- Additive Firebase-authenticated reviewed-event metadata sync.
-- Deliberately separate from gate_events/device evidence and event_media; no media is stored.
create table if not exists public.reviewed_event_metadata (
    event_id text primary key check (event_id ~ '^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'),
    owner_uid text not null check (owner_uid = '1lmQetYFNbfIyXRSOOgYPYE9uTs2'),
    campus_id text not null default 'srm-trp' check (campus_id = 'srm-trp'),
    occurred_at timestamptz not null,
    camera_id text not null default '' check (char_length(camera_id) <= 128),
    direction text not null default 'UNKNOWN' check (direction in ('IN', 'OUT', 'UNKNOWN')),
    vehicle_type text not null default 'unknown' check (char_length(vehicle_type) <= 64),
    plate text not null default '' check (char_length(plate) <= 16),
    status text not null check (status in ('accepted', 'pending', 'rejected', 'confirmed', 'corrected')),
    reviewed_at timestamptz not null,
    updated_at timestamptz not null,
    synced_at timestamptz not null default now()
);
create index if not exists idx_reviewed_event_metadata_time
    on public.reviewed_event_metadata (campus_id, occurred_at desc);
alter table public.reviewed_event_metadata enable row level security;
revoke all on public.reviewed_event_metadata from public, anon, authenticated;
grant all on public.reviewed_event_metadata to service_role;
comment on table public.reviewed_event_metadata is
    'Reviewed event metadata synced by the Firebase-token-verifying edge function. Contains no images or video.';
