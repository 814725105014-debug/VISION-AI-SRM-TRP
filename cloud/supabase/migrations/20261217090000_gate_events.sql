-- VISION AI 0.11: events recorded by the gate PCs themselves, so their evidence can be uploaded.
-- ADDITIVE ONLY. Phase 1 `transport_portal.events` is not touched; the event lookup now also
-- finds events a registered gate device has reported.

create table if not exists public.gate_events (
    event_id        text primary key check (event_id ~ '^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$'),
    campus_id       text not null check (campus_id ~ '^[a-z0-9][a-z0-9_-]{0,31}$'),
    gate_id         text not null check (gate_id ~ '^[a-z0-9][a-z0-9_-]{0,31}$'),
    device_row_id   uuid not null references public.campus_devices(id) on delete restrict,
    camera_id       text not null default '',
    occurred_at     timestamptz not null,
    direction       text not null default 'UNKNOWN' check (direction in ('IN', 'OUT', 'UNKNOWN')),
    vehicle_type    text not null default 'unknown',
    plate           text not null default '' check (length(plate) <= 16),
    -- The local status: only accepted/confirmed/corrected plates are registrations; pending and
    -- rejected readings stay marked as such and are never shown as confirmed.
    status          text not null check (status in ('accepted', 'pending', 'rejected', 'confirmed', 'corrected')),
    ocr_confidence  real not null default 0,
    created_at      timestamptz not null default now(),
    updated_at      timestamptz not null default now()
);
create index if not exists idx_gate_events_campus_time on public.gate_events (campus_id, occurred_at desc);
create index if not exists idx_gate_events_plate on public.gate_events (campus_id, plate);

drop trigger if exists trg_gate_events_touch on public.gate_events;
create trigger trg_gate_events_touch before update on public.gate_events
    for each row execute function public.vision_ai_touch_updated_at();

alter table public.gate_events enable row level security;
revoke all on public.gate_events from public, anon, authenticated;
grant all on public.gate_events to service_role;
grant select on public.gate_events to authenticated;

drop policy if exists gate_events_select_campus on public.gate_events;
create policy gate_events_select_campus on public.gate_events
    for select to authenticated
    using (campus_id = public.vision_ai_jwt_claim('campus_id'));

-- Insert or update one event for a device. The campus and gate always come from the device row,
-- never from the request, and a device can only change events it reported itself.
create or replace function public.vision_ai_register_gate_event(
    p_device uuid,
    p_event_id text,
    p_camera_id text,
    p_occurred_at timestamptz,
    p_direction text,
    p_vehicle_type text,
    p_plate text,
    p_status text,
    p_ocr_confidence real
)
returns table (event_id text, created boolean)
language plpgsql security definer set search_path = public as $$
declare
    dev public.campus_devices%rowtype;
    owner uuid;
begin
    select * into dev from public.campus_devices where id = p_device and revoked_at is null;
    if not found then
        raise exception 'device not active' using errcode = '42501';
    end if;
    select g.device_row_id into owner from public.gate_events g where g.event_id = p_event_id;
    if found and owner <> p_device then
        raise exception 'event belongs to another device' using errcode = '42501';
    end if;
    insert into public.gate_events as g (
        event_id, campus_id, gate_id, device_row_id, camera_id, occurred_at,
        direction, vehicle_type, plate, status, ocr_confidence
    ) values (
        p_event_id, dev.campus_id, dev.gate_id, p_device, left(coalesce(p_camera_id, ''), 64),
        p_occurred_at, p_direction, left(coalesce(p_vehicle_type, 'unknown'), 32),
        left(coalesce(p_plate, ''), 16), p_status, coalesce(p_ocr_confidence, 0)
    )
    on conflict on constraint gate_events_pkey do update set
        camera_id = excluded.camera_id,
        direction = excluded.direction,
        vehicle_type = excluded.vehicle_type,
        plate = excluded.plate,
        status = excluded.status,
        ocr_confidence = excluded.ocr_confidence;
    return query select p_event_id, owner is null;
end;
$$;
revoke all on function public.vision_ai_register_gate_event(uuid, text, text, timestamptz, text, text, text, text, real)
    from public, anon, authenticated;
grant execute on function public.vision_ai_register_gate_event(uuid, text, text, timestamptz, text, text, text, text, real)
    to service_role;

-- The event lookup used before evidence is accepted: Phase 1 events first, then gate events.
create or replace function public.vision_ai_event_lookup(p_event_id text)
returns table (event_id text, gate text, camera_id text, flagged boolean, demo boolean)
language sql stable security definer set search_path = transport_portal, public as $$
    select * from (
        select e._id::text, e.gate, e.camera_id, e.flagged, e.demo
        from transport_portal.events e
        where e._id = p_event_id
        union all
        select g.event_id, g.gate_id, g.camera_id, false, false
        from public.gate_events g
        where g.event_id = p_event_id
    ) found
    limit 1;
$$;
revoke all on function public.vision_ai_event_lookup(text) from public, anon, authenticated;
grant execute on function public.vision_ai_event_lookup(text) to service_role;
